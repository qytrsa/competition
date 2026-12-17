# -*- coding: utf-8 -*-
"""CLIP 微调对照实验 A/B/C（T4）。

A 零样本基线：不更新任何参数，直接评测预训练 CLIP 的检索性能
B 冻结主干微调：冻结视觉塔与文本塔，只训练视觉投影层 visual_projection
C 局部解冻微调：再解冻视觉塔最后一个 Transformer Block，其余冻结

三组共用：同一份预训练权重、同一数据划分、同一评测流程（同一 metrics 口径）、同一 batch 采样器。

用法（训练环境，HF 权重复用本地缓存）：
  python scripts/train.py --config configs/exp_b_frozen_proj.json
  python scripts/train.py --config configs/exp_a_zeroshot.json
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ["USE_HUB_KERNELS"] = "NO"          # 离线环境不加载 HF hub kernels（默认会尝试联网取 kernels-community/activation）
sys.path.insert(0, str(LAB / "scripts"))

import numpy as np                                                        # noqa: E402
import torch                                                             # noqa: E402

from clip_common import (CLIPImageEncoder, CoilTrainDataset, PKBatchSampler,  # noqa: E402
                         apply_freeze_policy, build_model, embed_items,
                         load_index, param_fingerprint, supervised_contrastive_loss)
from metrics import retrieval_metrics                                    # noqa: E402


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def eval_split(model, index, size, device, tag):
    gallery = embed_items(model, index["gallery"], size, device=device)
    queries = embed_items(model, index["queries"], size, device=device)
    m = retrieval_metrics(queries, gallery, index["q2pos"])
    print(f"    [{tag}] R@1={m['recall_at_1']:.4f} R@5={m['recall_at_5']:.4f} "
          f"R@10={m['recall_at_10']:.4f} mAP={m['map']:.4f}")
    return m


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable, "frozen": total - trainable}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run", default=None)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if args.run is not None and (not args.run or args.run in (".", "..") or Path(args.run).name != args.run):
        ap.error("Expected a single run directory name")
    if not args.device.startswith("cuda") or not torch.cuda.is_available():
        ap.error("R1 requires a CUDA GPU")

    cfg = json.loads((LAB / args.config).read_text(encoding="utf-8"))
    exp = cfg["exp"]
    seed = cfg.get("seed", 0)
    run_name = args.run or f"r1_e06_clipb32_exp{exp.lower()}_s{seed}"
    run_dir = LAB / "runs" / run_name
    if run_dir.exists():
        raise SystemExit(f"{run_dir} 已存在，为不覆盖历史结果请换 run 名")
    run_dir.mkdir(parents=True)
    ckpt_dir = LAB / "checkpoints" / run_name
    ckpt_dir.mkdir(parents=True, exist_ok=False)

    set_seed(seed)
    size = cfg.get("image_size", 224)
    device = args.device
    print(f"== 实验 {exp} | run {run_name} | 图像 {size} | 设备 {torch.cuda.get_device_name(0)}")

    model = build_model(cfg["model_id"]).to(device)
    names = apply_freeze_policy(model, exp)
    counts = count_params(model)
    print(f"   参数量：总 {counts['total']:,} | 可训练 {counts['trainable']:,} | 冻结 {counts['frozen']:,}")
    print(f"   可训练参数：{names if len(names) < 6 else names[:3] + ['...'] + names[-2:]}")
    fp_before = param_fingerprint(model)

    val_index = load_index(cfg["data"]["val_index"])
    log = {"run": run_name, "exp": exp, "config": cfg, "params": counts,
           "trainable_names": names, "epochs": []}

    # ---------- 实验 A：零样本，不训练 ----------
    if exp == "A":
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        m_val = eval_split(model, val_index, size, device, "val")
        log["val_initial"] = m_val
        log["zero_shot_eval_sec"] = round(time.perf_counter() - t0, 2)
        log["vram_peak_mb"] = round(torch.cuda.max_memory_allocated() / 1024 ** 2, 1)
        log["frozen_unchanged"] = param_fingerprint(model) == fp_before
        (run_dir / "metrics.json").write_text(
            json.dumps({"metrics": m_val, "params": counts,
                        "vram_peak_mb": log["vram_peak_mb"]}, ensure_ascii=False, indent=2),
            encoding="utf-8")
        (run_dir / "config.json").write_text(json.dumps(log, ensure_ascii=False, indent=2),
                                             encoding="utf-8")
        print(f"   零样本基线完成，用时 {log['zero_shot_eval_sec']}s，"
              f"显存峰值 {log['vram_peak_mb']} MB")
        return 0

    # ---------- 训练准备 ----------
    train_records = load_index(cfg["data"]["train_index"])["records"]
    ds = CoilTrainDataset(train_records, size)
    sampler = PKBatchSampler(train_records,
                             instances_per_batch=cfg["instances_per_batch"],
                             views_per_instance=cfg["views_per_instance"],
                             batches_per_epoch=cfg.get("batches_per_epoch"),
                             seed=seed)
    loader = torch.utils.data.DataLoader(ds, batch_sampler=sampler, num_workers=0)

    proj_params = [p for n, p in model.named_parameters()
                   if p.requires_grad and n.startswith("clip.visual_projection")]
    back_params = [p for n, p in model.named_parameters()
                   if p.requires_grad and not n.startswith("clip.visual_projection")]
    groups = [{"params": proj_params, "lr": cfg["lr_projection"]}]
    if back_params:
        groups.append({"params": back_params, "lr": cfg["lr_backbone"]})
    opt = torch.optim.AdamW(groups, weight_decay=cfg.get("weight_decay", 0.01))

    total_steps = sampler.n_batches * cfg["epochs"]
    warmup = max(1, int(0.1 * total_steps))

    def lr_lambda(step):
        if step < warmup:
            return (step + 1) / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1 + np.cos(np.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    amp_dtype = torch.bfloat16 if cfg.get("amp_dtype", "bf16") == "bf16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

    best = {"map": -1.0, "epoch": -1}
    log_path = run_dir / "train_log.jsonl"
    print(f"   训练集 {len(train_records)} 张 / {len(sampler.insts)} 实例 | "
          f"每 batch {cfg['instances_per_batch']}×{cfg['views_per_instance']} | "
          f"每 epoch {sampler.n_batches} 步 × {cfg['epochs']} epoch")

    for epoch in range(1, cfg["epochs"] + 1):
        sampler.set_epoch(epoch)
        model.train()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        losses = []
        for imgs, labels in loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=amp_dtype):
                emb = model(imgs)
                loss = supervised_contrastive_loss(emb, labels, cfg.get("temperature", 0.07))
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(float(loss.item()))
        train_sec = time.perf_counter() - t0
        vram = torch.cuda.max_memory_allocated() / 1024 ** 2
        model.eval()
        m_val = eval_split(model, val_index, size, device, "val")
        rec = {"epoch": epoch, "loss": float(np.mean(losses)), "sec": round(train_sec, 1),
               "vram_peak_mb": round(vram, 1), "lr_proj": opt.param_groups[0]["lr"],
               "lr_backbone": opt.param_groups[1]["lr"] if len(opt.param_groups) > 1 else None,
               **{f"val_{k}": v for k, v in m_val.items()}}
        log["epochs"].append(rec)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"   epoch {epoch}/{cfg['epochs']} loss={rec['loss']:.4f} "
              f"耗时 {rec['sec']}s 显存 {rec['vram_peak_mb']} MB")

        if m_val["map"] > best["map"]:
            best = {"map": m_val["map"], "epoch": epoch}
            trainable = {n: p.detach().cpu() for n, p in model.named_parameters()
                         if p.requires_grad}
            torch.save({"epoch": epoch, "exp": exp, "metrics": m_val,
                        "state": trainable}, ckpt_dir / "best_trainable.pt")
            print(f"   保存最佳权重（val mAP={m_val['map']:.4f}）")

    fp_after = param_fingerprint(model)
    frozen_ok = fp_before == fp_after
    changed = [n for n in fp_before if fp_before[n] != fp_after.get(n)]
    log.update({"best": best, "frozen_unchanged": frozen_ok,
                "changed_frozen_params": changed,
                "vram_peak_mb": max(r["vram_peak_mb"] for r in log["epochs"]),
                "epoch_sec_mean": round(float(np.mean([r["sec"] for r in log["epochs"]])), 1),
                "final_val": log["epochs"][-1] and {k: log["epochs"][-1][f"val_{k}"]
                                                   for k in ("recall_at_1", "recall_at_5",
                                                             "recall_at_10", "map")}})
    (run_dir / "config.json").write_text(json.dumps(log, ensure_ascii=False, indent=2),
                                         encoding="utf-8")
    best_m = [r for r in log["epochs"] if r["epoch"] == best["epoch"]][0]
    (run_dir / "metrics.json").write_text(json.dumps({
        "metrics": {k: best_m[f"val_{k}"] for k in
                    ("recall_at_1", "recall_at_5", "recall_at_10", "map")},
        "best_epoch": best["epoch"], "params": counts,
        "vram_peak_mb": log["vram_peak_mb"],
        "epoch_sec_mean": log["epoch_sec_mean"],
        "frozen_unchanged": frozen_ok, "changed_frozen_params": changed,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n最佳 epoch {best['epoch']}（val mAP {best['map']:.4f}）| "
          f"冻结参数未被改动：{frozen_ok} | 输出 {run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
