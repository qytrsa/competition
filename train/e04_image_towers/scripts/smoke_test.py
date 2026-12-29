# -*- coding: utf-8 -*-
"""E4 图像塔管线冒烟测试（离线，不下载权重；可选 --open-clip / --scene-eval）。

默认（快速，CPU 几秒）：
  - transform 与 eval/e4_tower_screening.py 的 preprocess_image 数值等价
  - PKBatchSampler 实例组成、可复现、无重复图
  - apply_freeze_policy 三档策略 + train_one_epoch 只更新可训练参数、冻结 BN 不漂移
  - SupCon 损失有限、无正样本报错
  - checkpoint 存取往返与策略不匹配校验
  - swap_eval 在 oracle 嵌入上 mAP=1.0
  - 真实 train_index.csv / scenes_val_index.json 与训练/验证实例互斥

--open-clip：实例化 SigLIP-B/16、MobileCLIP2-S2/S0 随机结构，检查冻结分组、
  可训练参数量并做一次前向+反向（不下载权重）。
--scene-eval：用预训练权重（会按需下载）在真实合成场景集上跑完整
  evaluate_scenes，可与 reports/e4_tower_prescreen_1229.md 的零样本锚点核对。
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
REPO = LAB.parents[1]
sys.path.insert(0, str(LAB / "scripts"))

import numpy as np                                                        # noqa: E402
import torch                                                             # noqa: E402
import torch.nn as nn                                                    # noqa: E402
import torch.nn.functional as F                                          # noqa: E402
from PIL import Image                                                    # noqa: E402
from torch.utils.data import DataLoader, Dataset                         # noqa: E402

from towers import (ALPHA_GRID, apply_freeze_policy, build_model,          # noqa: E402
                    freeze_groups, lr_param_groups, load_trainable_checkpoint,
                    param_fingerprint, save_trainable_checkpoint,
                    set_frozen_bn_eval, supervised_contrastive_loss,
                    spec_to_jsonable)
from data import (PKBatchSampler, build_transform, load_scene_eval,        # noqa: E402
                  load_sop_train)
from scene_eval import evaluate_scenes, sweep_eval                       # noqa: E402
from train import train_one_epoch                                         # noqa: E402


# ---------------- 假模型（离线测试用，结构与 open_clip ViT 命名一致） ----------------

class _FakeResBlock(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.ln_1 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, d))

    def forward(self, x):
        return x + self.mlp(self.ln_1(x))


class _FakeVisual(nn.Module):
    def __init__(self, d=8):
        super().__init__()
        self.conv1 = nn.Conv2d(3, d, kernel_size=8, stride=8)
        self.bn = nn.BatchNorm1d(d)
        self.ln_pre = nn.LayerNorm(d)
        self.transformer = nn.Module()
        self.transformer.resblocks = nn.ModuleList([_FakeResBlock(d), _FakeResBlock(d)])
        self.ln_post = nn.LayerNorm(d)
        self.proj = nn.Parameter(torch.randn(d, d) * 0.02)

    def forward(self, x):
        x = self.conv1(x).flatten(2).transpose(1, 2)
        x = self.ln_pre(x)
        for b in self.transformer.resblocks:
            x = b(x)
        x = self.ln_post(x).mean(1)
        x = self.bn(x)
        return x @ self.proj


class _FakeText(nn.Module):
    def __init__(self, d=8):
        super().__init__()
        self.embed = nn.Embedding(32, d)
        self.proj = nn.Linear(d, d)

    def forward(self, tokens):
        return self.proj(self.embed(tokens).mean(1))


class FakeCLIP(nn.Module):
    def __init__(self, d=8):
        super().__init__()
        self.embed_dim = d
        self.visual = _FakeVisual(d)
        self.text = _FakeText(d)

    def encode_image(self, x):
        return self.visual(x)

    def encode_text(self, tokens):
        return self.text(tokens)


class _TensorLabelDataset(Dataset):
    def __init__(self, labels, shape=(3, 24, 24)):
        self.labels = labels
        self.shape = shape

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        g = torch.Generator().manual_seed(1000 + i)
        return torch.randn(*self.shape, generator=g), self.labels[i]


# ---------------- 测试项 ----------------

def test_real_indexes():
    scene = load_scene_eval()
    assert scene["labels"]["label_mode"] == "swap_aware"
    assert len(scene["q_paths"]) == 96 and len(scene["g_paths"]) == 288
    assert len(scene["names"]) == 96 and len(scene["uniq_names"]) <= 10
    assert all(Path(p).is_file() for p in scene["q_paths"][:3] + scene["g_paths"][:3])

    records, cids = load_sop_train("data/splits/train_index.csv",
                                   "data/raw/Stanford_Online_Products")
    assert len(records) == 59551 and len(cids) == 11318
    assert min(r["label"] for r in records) == 0
    assert max(r["label"] for r in records) == len(cids) - 1
    train_ids = {r["instance"] for r in records}
    scene_ids = ({str(r["query_class_id"]) for r in scene["records"]}
                 | {str(r["swap_class_id"]) for r in scene["records"]})
    assert not (train_ids & scene_ids), "训练集与合成场景集实例重叠"
    return scene


def test_transform_matches_prescreen(scene):
    import e4_tower_screening as e4s
    from data import resolve
    p = str(resolve(scene["q_paths"][0]))
    mean = (0.5, 0.5, 0.5)
    std = (0.5, 0.5, 0.5)
    tf = build_transform(224, mean, std, Image.BICUBIC, train=False)
    got = tf(Image.open(p).convert("RGB")).numpy()
    ref = e4s.preprocess_image(p, 224, mean, std, Image.BICUBIC)
    assert got.shape == ref.shape == (3, 224, 224)
    diff = float(np.abs(got - ref).max())
    assert diff < 1e-5, f"评测 transform 与预筛口径差异 {diff}"
    train_tf = build_transform(224, mean, std, Image.BICUBIC, train=True)
    x = train_tf(Image.open(p).convert("RGB"))
    assert x.shape == (3, 224, 224) and torch.isfinite(x).all()
    return diff


def test_pk_sampler():
    records = []
    for ii, n in enumerate((4, 4, 4, 2, 3)):
        for _ in range(n):
            records.append({"instance": f"i{ii}", "label": ii, "path": "x"})
    sampler = PKBatchSampler(records, instances_per_batch=3, views_per_instance=4,
                             batches_per_epoch=5, seed=7)
    assert len(sampler) == 5
    sampler.set_epoch(0)
    b0 = list(sampler)
    sampler.set_epoch(0)
    assert list(sampler) == b0, "同 seed/epoch 采样应可复现"
    for batch in b0:
        insts = [records[i]["instance"] for i in batch]
        assert len(set(insts)) == 3, "每个 batch 应含 P 个不同实例"
        for inst in set(insts):
            idxs = [i for i in batch if records[i]["instance"] == inst]
            assert len(idxs) == min(4, len(set(j for j in range(len(records))
                                               if records[j]["instance"] == inst)))
            assert len(set(idxs)) == len(idxs), "同一实例不应重复取同一张图"
    sampler.set_epoch(1)
    b1 = list(sampler)
    assert b1 != b0

    labels = [r["label"] for r in records]
    ds = _TensorLabelDataset(labels)
    loader = DataLoader(ds, batch_sampler=sampler, num_workers=0)
    model = FakeCLIP()
    names = apply_freeze_policy(model, "proj")
    assert names == ["visual.proj"]
    opt = torch.optim.AdamW(lr_param_groups(model, 1e-2, 1e-2), weight_decay=0.0)
    fp_before = param_fingerprint(model)
    bn_mean_before = model.visual.bn.running_mean.clone()
    proj_before = model.visual.proj.detach().clone()
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
    losses = train_one_epoch(model, loader, opt, sched, device="cpu",
                             amp_dtype=None, scaler=None, grad_clip=1.0, temperature=0.07)
    assert len(losses) == 5 and all(np.isfinite(losses))
    assert not torch.equal(model.visual.proj.detach(), proj_before), "可训练参数未更新"
    assert param_fingerprint(model) == fp_before, "冻结参数被改动"
    assert torch.equal(model.visual.bn.running_mean, bn_mean_before), "冻结 BN 统计发生漂移"

    # last_block 与 full 策略
    m2 = FakeCLIP()
    n_last = apply_freeze_policy(m2, "last_block")
    g = freeze_groups(m2)
    assert set(n_last) == set(g["head"]) | set(g["last_block"])
    assert all("resblocks.1." in n or n == "visual.proj" or n.startswith("visual.ln_post.")
               for n in n_last), n_last
    assert not any("resblocks.0." in n for n in n_last)
    m3 = FakeCLIP()
    n_full = apply_freeze_policy(m3, "full")
    assert all(n.startswith("visual.") for n in n_full)
    assert not any(p.requires_grad for n, p in m3.named_parameters()
                   if not n.startswith("visual.")), "文本塔必须保持冻结"
    assert len(n_full) > len(n_last) > len(names)
    return len(b0), len(names)


def test_loss_and_checkpoint():
    torch.manual_seed(0)
    e = F.normalize(torch.randn(6, 8), dim=-1)
    labels = torch.tensor([0, 0, 1, 1, 2, 2])
    loss = supervised_contrastive_loss(e, labels, 0.07)
    assert torch.isfinite(loss)
    try:
        supervised_contrastive_loss(e, torch.arange(6), 0.07)
        raise AssertionError("无正样本应报错")
    except RuntimeError:
        pass

    model = FakeCLIP()
    apply_freeze_policy(model, "last_block")
    with torch.no_grad():
        model.visual.proj.add_(0.5)
    model.visual.bn.running_mean.fill_(0.123)
    with tempfile.TemporaryDirectory() as td:
        ckpt = Path(td) / "best_trainable.pt"
        save_trainable_checkpoint(ckpt, model, {"run": "t", "epoch": 1, "metrics": {"map": 0.5}})
        fresh = FakeCLIP()
        apply_freeze_policy(fresh, "last_block")
        blob = load_trainable_checkpoint(fresh, ckpt, device="cpu")
        assert blob["epoch"] == 1
        assert torch.equal(fresh.visual.proj.detach(), model.visual.proj.detach())
        assert torch.equal(fresh.visual.bn.running_mean, model.visual.bn.running_mean), "BN buffer 未恢复"
        wrong = FakeCLIP()
        apply_freeze_policy(wrong, "proj")
        try:
            load_trainable_checkpoint(wrong, ckpt, device="cpu")
            raise AssertionError("策略不匹配应报错")
        except ValueError:
            pass
    return float(loss)


def test_sweep_eval(scene):
    import recall_swapaware as sw
    labels = scene["labels"]
    q_or, g_or = sw.oracle_embeddings(labels["gal_ident"], labels["query_ident"], seed=0)
    rng = np.random.default_rng(1)
    t = rng.normal(size=q_or.shape)
    t = t / np.linalg.norm(t, axis=1, keepdims=True)
    rows, best, at05 = sweep_eval(q_or, t, g_or, scene["q2pos"], ALPHA_GRID)
    assert len(rows) == len(ALPHA_GRID) == 11
    r1 = next(r for r in rows if r["alpha"] == 1.0)
    assert abs(r1["map"] - 1.0) < 1e-9
    assert abs(best["map"] - 1.0) < 1e-9
    assert abs(at05["alpha"] - 0.5) < 1e-12
    try:
        sweep_eval(q_or, t, g_or, scene["q2pos"], [0.0, 1.0])
        raise AssertionError("缺 0.5 应报错")
    except ValueError:
        pass
    return best["map"]


def test_open_clip_arch(keys=("siglip_b16", "mobileclip2_s2", "mobileclip2_s0", "vit_b16")):
    results = {}
    for key in keys:
        t0 = time.time()
        model, spec = build_model(key, device="cpu", pretrained=False)
        g = freeze_groups(model)
        n_proj = apply_freeze_policy(model, "proj")
        c_proj = sum(p.numel() for p in model.parameters() if p.requires_grad)
        n_last = apply_freeze_policy(model, "last_block")
        c_last = sum(p.numel() for p in model.parameters() if p.requires_grad)
        counts = {
            "total": sum(p.numel() for p in model.parameters()),
            "proj": c_proj,
            "last_block": c_last,
        }
        assert len(n_proj) < len(n_last)
        assert all(p.requires_grad is False for n, p in model.named_parameters()
                   if not n.startswith("visual."))
        model.train()
        set_frozen_bn_eval(model)
        x = torch.randn(2, 3, 224, 224)
        out = F.normalize(model.encode_image(x).float(), dim=-1)
        loss = out.square().mean()
        loss.backward()
        trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        assert any(p.grad is not None and torch.isfinite(p.grad).all() for _, p in trainable), \
            f"{key}: 无可训练梯度"
        assert all(p.grad is None for n, p in model.named_parameters() if not p.requires_grad)
        results[key] = {
            "spec": spec_to_jsonable(spec),
            "head_tensors": len(g["head"]), "last_block_tensors": len(g["last_block"]),
            "params": counts, "loss": float(loss.detach()),
            "sec": round(time.time() - t0, 1),
        }
        print(f"   [open-clip] {key}: head {len(g['head'])} / last_block {len(g['last_block'])} 张量 | "
              f"proj {counts['proj']:,} | last_block {counts['last_block']:,} / "
              f"total {counts['total']:,} | loss {results[key]['loss']:.4f} | "
              f"{results[key]['sec']}s")
        del model
    return results


def test_scene_eval_pretrained(key="mobileclip2_s0", device="cpu"):
    model, spec = build_model(key, device=device, pretrained=True)
    apply_freeze_policy(model, "last_block")
    t0 = time.time()
    res = evaluate_scenes(model, spec, device=device, size=224, alpha_grid=ALPHA_GRID,
                          batch_size=32, num_workers=0)
    print(f"   [scene-eval] {key} 预训练零样本: best mAP={res['best']['map']:.4f} "
          f"@α={res['best_alpha_by_map']:.1f} R@10={res['best']['recall_at_10']:.4f} "
          f"| α=0.5 mAP={res['alpha_0.5']['map']:.4f} | {time.time() - t0:.1f}s")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--open-clip", action="store_true")
    ap.add_argument("--scene-eval", action="store_true")
    ap.add_argument("--scene-model", default="mobileclip2_s0")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    summary = {}
    scene = test_real_indexes()
    print("[PASS] 真实索引：96q/288g swap_aware，train_index 59,551 图 / 11,318 实例，训练∩场景=0")
    diff = test_transform_matches_prescreen(scene)
    print(f"[PASS] 评测 transform 与 e4_tower_screening.preprocess_image 等价（max diff {diff:.2e}）")
    nb, nproj = test_pk_sampler()
    print(f"[PASS] PK 采样 / 冻结策略 / 训练一步：5 batch，proj 可训练张量 {nproj}，冻结参数与 BN 未变")
    loss = test_loss_and_checkpoint()
    print(f"[PASS] SupCon loss={loss:.4f} 有限；checkpoint 往返与策略校验通过")
    m = test_sweep_eval(scene)
    print(f"[PASS] sweep_eval oracle mAP={m:.4f}")
    summary["default"] = {"ok": True, "transform_max_diff": diff, "supcon_loss": loss}

    if args.open_clip:
        summary["open_clip"] = test_open_clip_arch()
        print("[PASS] open_clip 三候选 + ViT-B/16 结构/冻结/单步反向通过")
    if args.scene_eval:
        res = test_scene_eval_pretrained(args.scene_model, device=args.device)
        summary["scene_eval"] = {k: res[k] for k in ("best_alpha_by_map", "best", "alpha_0.5")}
        print("[PASS] 预训练权重完整场景评测通过")
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
    print("ALL PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())