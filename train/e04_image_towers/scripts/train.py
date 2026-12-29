# -*- coding: utf-8 -*-
"""E4 图像塔实例级对比训练（swap-aware 合成场景逐 epoch 评测）。

- 数据：SOP 训练集（data/splits/train_index.csv，class_id 作实例标签），
  PK 采样，轻量几何+光照增强。
- 损失：实例级监督对比损失（SupCon，温度 0.07）。
- 冻结：默认 last_block（投影/池化头 + 最后一个 block；文本塔始终冻结）。
- 评测：每个 epoch 在 scenes_val_index.json（96q/288g，swap-aware）上按
  α∈{0,0.1,…,1} 融合图像/类名文本嵌入，指标走 eval/recall.py。
- 输出：runs/<run_id>/ 五件套（config.json、metrics.json、train_log.jsonl、
  profile.json 占位、conclusion.txt）+ checkpoints/<run_id>/ 权重。

训练需要 CUDA GPU（冻结视觉塔 + BF16 AMP）。用法见 configs/ 与 README.md。
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
REPO = LAB.parents[1]
sys.path.insert(0, str(LAB / "scripts"))

import numpy as np                                                        # noqa: E402
import torch                                                             # noqa: E402
import torch.nn.functional as F                                          # noqa: E402
from torch.utils.data import DataLoader                                  # noqa: E402

from towers import (ALPHA_GRID, CANDIDATES, POLICIES, apply_freeze_policy,  # noqa: E402
                    build_model, freeze_groups, lr_param_groups,
                    param_fingerprint, save_trainable_checkpoint,
                    set_frozen_bn_eval, spec_to_jsonable,
                    supervised_contrastive_loss)
from data import (PKBatchSampler, SOPTrainDataset, build_transform,      # noqa: E402
                  load_sop_train)
from scene_eval import evaluate_scenes                                   # noqa: E402


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable, "frozen": total - trainable}


def find_config(path_str):
    p = Path(path_str)
    if p.is_file():
        return p.resolve()
    q = LAB / p
    if q.is_file():
        return q.resolve()
    raise SystemExit(f"找不到配置文件 {path_str}")


def validate_config(cfg):
    for k in ("model_key", "freeze_policy", "data", "epochs",
              "instances_per_batch", "views_per_instance",
              "lr_head", "lr_last_block"):
        if k not in cfg:
            raise SystemExit(f"配置缺字段 {k}")
    if cfg["model_key"] not in CANDIDATES:
        raise SystemExit(f"未知 model_key {cfg['model_key']}；可选 {list(CANDIDATES)}")
    if cfg["freeze_policy"] not in POLICIES:
        raise SystemExit(f"未知 freeze_policy {cfg['freeze_policy']}；可选 {POLICIES}")
    for k in ("sop_root", "train_index", "scene_index"):
        if k not in cfg["data"]:
            raise SystemExit(f"配置 data 缺字段 {k}")
    grid = cfg.get("alpha_grid", ALPHA_GRID)
    if not any(abs(float(a) - 0.5) < 1e-9 for a in grid):
        raise SystemExit("alpha_grid 必须包含 0.5")
    if int(cfg["epochs"]) < 1:
        raise SystemExit("epochs 必须 >= 1")
    if int(cfg["views_per_instance"]) < 2:
        raise SystemExit("views_per_instance 必须 >= 2，否则 batch 内没有正样本")
    if int(cfg.get("internal_size", 224)) <= 0:
        raise SystemExit("internal_size 必须为正整数")


def train_one_epoch(model, loader, opt, sched, device, amp_dtype=None,
                    scaler=None, grad_clip=1.0, temperature=0.07):
    """跑一个 epoch，返回每步 loss 列表。CPU 路径关闭 autocast，便于冒烟测试。"""
    model.train()
    set_frozen_bn_eval(model)
    use_amp = str(device).startswith("cuda") and amp_dtype is not None
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    losses = []
    for imgs, labels in loader:
        imgs = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        if use_amp:
            with torch.autocast("cuda", dtype=amp_dtype):
                e = model.encode_image(imgs)
        else:
            e = model.encode_image(imgs)
        e = F.normalize(e.float(), dim=-1)
        loss = supervised_contrastive_loss(e, labels, temperature)
        if scaler is not None and scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            if grad_clip and grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(trainable_params, grad_clip)
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            if grad_clip and grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(trainable_params, grad_clip)
            opt.step()
        if sched is not None:
            sched.step()
        losses.append(float(loss.detach().cpu()))
    return losses


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run", default=None, help="run 目录名，默认 e04_<key>_<policy>_s<seed>")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batches-per-epoch", type=int, default=None)
    ap.add_argument("--num-workers", type=int, default=None)
    ap.add_argument("--allow-cpu", action="store_true",
                    help="仅用于极小数据冒烟验证；正式训练请用 CUDA")
    args = ap.parse_args()
    if args.run is not None and (not args.run or args.run in (".", "..")
                                 or Path(args.run).name != args.run):
        ap.error("Expected a single run directory name")
    if not (args.device.startswith("cuda") and torch.cuda.is_available()):
        if not (args.allow_cpu and args.device == "cpu"):
            ap.error("E4 实例级训练需要 CUDA GPU；极小数据冒烟可加 --device cpu --allow-cpu")

    cfg = json.loads(find_config(args.config).read_text(encoding="utf-8"))
    validate_config(cfg)
    key = cfg["model_key"]
    policy = cfg["freeze_policy"]
    seed = int(cfg.get("seed", 0))
    size = int(cfg.get("internal_size", 224))
    epochs = int(args.epochs if args.epochs is not None else cfg["epochs"])
    if epochs < 1:
        ap.error("--epochs 必须 >= 1")
    run_name = args.run or f"e04_{key}_{policy}_s{seed}"
    run_dir = LAB / "runs" / run_name
    if run_dir.exists():
        raise SystemExit(f"{run_dir} 已存在，为不覆盖历史结果请换 run 名")
    run_dir.mkdir(parents=True)
    ckpt_dir = LAB / "checkpoints" / run_name
    ckpt_dir.mkdir(parents=True, exist_ok=False)

    set_seed(seed)
    device = args.device
    dev_name = torch.cuda.get_device_name(0) if device.startswith("cuda") else "CPU (allow-cpu 冒烟)"
    print(f"== E4 图像塔训练 | run {run_name} | {key} ({cfg['freeze_policy']}) | "
          f"内部 {size} | 设备 {dev_name}")

    model, spec = build_model(key, device="cpu")
    trainable_names = apply_freeze_policy(model, policy)
    model.to(device)
    counts = count_params(model)
    groups = freeze_groups(model)
    print(f"   参数量：总 {counts['total']:,} | 可训练 {counts['trainable']:,} | "
          f"冻结 {counts['frozen']:,} | D={spec['embed_dim']}")
    print(f"   head {len(groups['head'])} 个参数张量 / last_block {len(groups['last_block'])} 个；"
          f"可训练参数示例 {trainable_names[:3]} ... {trainable_names[-2:]}")
    fp_before = param_fingerprint(model)

    # ---------- 数据 ----------
    train_records, train_cids = load_sop_train(cfg["data"]["train_index"], cfg["data"]["sop_root"])
    missing = []
    for r in train_records:
        if not Path(r["path"]).is_file():
            missing.append(r["path"])
            if len(missing) >= 5:
                break
    if missing:
        raise SystemExit(f"SOP 训练图缺失（例如 {missing[0]}），请检查 data.sop_root")
    train_tf = build_transform(size, spec["mean"], spec["std"], spec["interp"], train=True)
    ds = SOPTrainDataset(train_records, train_tf)
    sampler = PKBatchSampler(
        train_records,
        instances_per_batch=int(cfg["instances_per_batch"]),
        views_per_instance=int(cfg["views_per_instance"]),
        batches_per_epoch=args.batches_per_epoch if args.batches_per_epoch is not None
        else cfg.get("batches_per_epoch"),
        seed=seed,
    )
    num_workers = args.num_workers if args.num_workers is not None else int(cfg.get("num_workers", 8))
    loader_kwargs = dict(batch_sampler=sampler, num_workers=num_workers,
                         pin_memory=device.startswith("cuda"))
    if num_workers > 0:
        loader_kwargs.update(persistent_workers=True, prefetch_factor=2)
    loader = DataLoader(ds, **loader_kwargs)

    # ---------- 优化器 / 调度 ----------
    param_groups = lr_param_groups(model, cfg["lr_head"], cfg["lr_last_block"])
    opt = torch.optim.AdamW(param_groups, weight_decay=float(cfg.get("weight_decay", 0.01)))
    total_steps = sampler.n_batches * epochs
    warmup_ratio = float(cfg.get("warmup_ratio", 0.05))
    warmup = max(1, int(warmup_ratio * total_steps)) if warmup_ratio > 0 else 0

    def lr_lambda(step):
        if warmup and step < warmup:
            return (step + 1) / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1.0 + np.cos(np.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    amp_name = cfg.get("amp_dtype", "bf16")
    if amp_name not in ("bf16", "fp16"):
        raise SystemExit("amp_dtype 只能是 bf16 或 fp16")
    amp_dtype = torch.bfloat16 if amp_name == "bf16" else torch.float16
    scaler = (torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))
              if device.startswith("cuda") else None)
    grad_clip = float(cfg.get("grad_clip", 1.0))
    temperature = float(cfg.get("temperature", 0.07))
    alpha_grid = [float(a) for a in cfg.get("alpha_grid", ALPHA_GRID)]
    eval_batch_size = int(cfg.get("eval_batch_size", 64))

    print(f"   训练集 {len(train_records)} 张 / {len(train_cids)} 实例 | "
          f"每 batch {cfg['instances_per_batch']}×{cfg['views_per_instance']} | "
          f"每 epoch {sampler.n_batches} 步 × {epochs} epoch | amp={amp_name}")

    epochs_log = []
    best = {"map": -1.0, "epoch": -1}
    best_eval = None
    log_path = run_dir / "train_log.jsonl"

    for epoch in range(1, epochs + 1):
        sampler.set_epoch(epoch)
        if device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        losses = train_one_epoch(
            model, loader, opt, sched, device=device, amp_dtype=amp_dtype,
            scaler=scaler, grad_clip=grad_clip, temperature=temperature)
        train_sec = time.perf_counter() - t0
        vram = (round(torch.cuda.max_memory_allocated() / 1024 ** 2, 1)
                if device.startswith("cuda") else None)

        m_eval = evaluate_scenes(
            model, spec, index_path=cfg["data"]["scene_index"], device=device,
            size=size, alpha_grid=alpha_grid, batch_size=eval_batch_size, num_workers=0)
        b = m_eval["best"]
        rec = {
            "epoch": epoch,
            "loss": float(np.mean(losses)) if losses else None,
            "steps": len(losses),
            "sec": round(train_sec, 1),
            "vram_peak_mb": vram,
            "lr_groups": [round(float(g["lr"]), 10) for g in opt.param_groups],
            "val_scene_best": b,
            "val_scene_alpha": m_eval["best_alpha_by_map"],
            "val_scene_alpha_0.5": m_eval["alpha_0.5"],
        }
        epochs_log.append(rec)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"   epoch {epoch}/{epochs} loss={rec['loss']:.4f} 耗时 {rec['sec']}s"
              f"{'' if vram is None else f' 显存 {vram} MB'} | "
              f"scene mAP={b['map']:.4f} (α={b['alpha']:.1f}) "
              f"R@10={b['recall_at_10']:.4f}")

        if b["map"] > best["map"]:
            best = {"map": b["map"], "epoch": epoch}
            best_eval = m_eval
            save_trainable_checkpoint(
                ckpt_dir / "best_trainable.pt", model,
                {"run": run_name, "model_key": key, "freeze_policy": policy,
                 "epoch": epoch, "alpha": b["alpha"], "metrics": b})
            print(f"   保存最佳可训练权重（scene mAP={b['map']:.4f}）")

    # 最后一个 epoch 的权重（无论是否最佳）
    save_trainable_checkpoint(
        ckpt_dir / "last_trainable.pt", model,
        {"run": run_name, "model_key": key, "freeze_policy": policy,
         "epoch": epochs, "alpha": epochs_log[-1]["val_scene_alpha"],
         "metrics": epochs_log[-1]["val_scene_best"]})

    fp_after = param_fingerprint(model)
    frozen_ok = fp_before == fp_after
    changed = [n for n in fp_before if fp_before[n] != fp_after.get(n)]
    final_eval = m_eval
    final_b = epochs_log[-1]["val_scene_best"]
    best_b = best_eval["best"]
    best_m = {k: best_b[k] for k in ("alpha", "recall_at_1", "recall_at_5", "recall_at_10", "map")}

    config_doc = {
        "run": run_name,
        "model_key": key,
        "freeze_policy": policy,
        "seed": seed,
        "epochs": epochs,
        "batches_per_epoch": sampler.n_batches,
        "config": cfg,
        "spec": spec_to_jsonable(spec),
        "params": counts,
        "trainable_param_names": trainable_names,
        "freeze_group_sizes": {k: len(v) for k, v in groups.items()},
        "dataset": {
            "train_images": len(train_records),
            "train_instances": len(train_cids),
            "scene_query": final_eval["n_query"],
            "scene_gallery": final_eval["n_gallery"],
            "scene_label_mode": final_eval["label_mode"],
        },
        "best": {"epoch": best["epoch"], **best_m},
        "final": final_b,
        "frozen_unchanged": frozen_ok,
        "changed_frozen_params": changed,
    }
    (run_dir / "config.json").write_text(
        json.dumps(config_doc, ensure_ascii=False, indent=2), encoding="utf-8")

    metrics_doc = {
        "run": run_name,
        "model_key": key,
        "model_name": spec["model_name"],
        "pretrained": spec["pretrained"],
        "freeze_policy": policy,
        "label_mode": final_eval["label_mode"],
        "alpha": best_m["alpha"],
        "recall_at_1": best_m["recall_at_1"],
        "recall_at_5": best_m["recall_at_5"],
        "recall_at_10": best_m["recall_at_10"],
        "map": best_m["map"],
        "alpha_0.5": best_eval["alpha_0.5"],
        "final_alpha_0.5": final_eval["alpha_0.5"],
        "embed_dim": spec["embed_dim"],
        "internal_size": size,
        "latency_query_ms": None,
        "latency_gallery_ms": None,
        "latency_sum_ms": None,
        "compile_ok": None,
        "fallback_ops": [],
        "latency_note": "训练脚本不测设备时延；待成员乙在 AI Hub 编译剖析后回填",
        "best_epoch": best["epoch"],
        "final": final_b,
        "final_epoch": epochs,
        "params": counts,
        "frozen_unchanged": frozen_ok,
        "changed_frozen_params": changed,
        "sweep_best_epoch": best_eval["sweep"],
        "sweep_final_epoch": final_eval["sweep"],
        "note": "96q/288g 合成场景验证集（swap-aware）本地数值，非官方成绩",
    }
    (run_dir / "metrics.json").write_text(
        json.dumps(metrics_doc, ensure_ascii=False, indent=2), encoding="utf-8")

    (run_dir / "profile.json").write_text(json.dumps({
        "run": run_name,
        "status": "pending",
        "fields": ["latency_query_ms", "latency_gallery_ms", "latency_sum_ms",
                   "compile_ok", "fallback_ops"],
        "note": "待成员乙在 Qualcomm AI Hub 上编译、剖析后回填",
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    (run_dir / "conclusion.txt").write_text(
        f"E4 {run_name}: {spec['model_name']} {policy} 最佳 epoch {best['epoch']} "
        f"scene mAP {best_m['map']:.4f} @α={best_m['alpha']:.1f} "
        f"(R@10 {best_m['recall_at_10']:.4f})；本地合成场景，非官方成绩。\n",
        encoding="utf-8")

    print(f"\n最佳 epoch {best['epoch']}（scene mAP {best_m['map']:.4f} @α={best_m['alpha']:.1f}）"
          f" | 冻结参数未被改动：{frozen_ok} | 输出 {run_dir}")
    return 0 if frozen_ok else 1


if __name__ == "__main__":
    sys.exit(main())