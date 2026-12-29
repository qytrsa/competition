# -*- coding: utf-8 -*-
"""在 swap-aware 合成场景集上评测微调后的视觉塔（冻结文本塔，α 网格融合）。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from towers import LAB, REPO, ALPHA_GRID  # noqa: F401
from data import build_transform, ImagePathDataset, load_scene_eval

sys.path.insert(0, str(REPO / "eval"))
import recall as base                     # noqa: E402


@torch.no_grad()
def embed_image_paths(model, paths, transform, device="cpu", batch_size=64, num_workers=0):
    """按评测 transform 提取 L2 归一化图像嵌入（float32，与训练 AMP 解耦）。"""
    model.eval()
    ds = ImagePathDataset(paths, transform)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    embs = []
    for x in loader:
        x = x.to(device, non_blocking=True)
        e = model.encode_image(x)
        e = F.normalize(e.float(), dim=-1)
        embs.append(e.cpu().numpy().astype(np.float32))
    if not embs:
        return np.zeros((0, 0), dtype=np.float32)
    return np.concatenate(embs, axis=0)


@torch.no_grad()
def embed_text_names(model, tokenizer, names, device="cpu"):
    """提取类名文本嵌入（冻结文本塔，L2 归一化 float32）。"""
    model.eval()
    tokens = tokenizer(names)
    if isinstance(tokens, dict):
        tokens = tokens["input_ids"]
    if hasattr(tokens, "to"):
        tokens = tokens.to(device)
    t = model.encode_text(tokens)
    t = F.normalize(t.float(), dim=-1)
    return t.cpu().numpy().astype(np.float32)


def sweep_eval(v_emb, t_emb, g_emb, q2pos, alpha_grid=ALPHA_GRID):
    """q = α·v̂ + (1−α)·t̂，返回 (rows, best, at05)。

    best 按 mAP 取最大（并列时取网格中靠前的 α，与 e4_tower_screening 一致）。
    """
    if abs(float(alpha_grid[0])) > 1e-9 or abs(float(alpha_grid[-1]) - 1.0) > 1e-9:
        raise ValueError("alpha_grid 需覆盖 0.0–1.0")
    if not any(abs(float(a) - 0.5) < 1e-9 for a in alpha_grid):
        raise ValueError("alpha_grid 必须包含 0.5（metrics 归档需要）")
    rows = []
    for a in alpha_grid:
        a = float(a)
        q = a * v_emb + (1.0 - a) * t_emb
        r = base.recall_at_k(q, g_emb, q2pos)
        m = base.map_at_all(q, g_emb, q2pos)
        rows.append({
            "alpha": a,
            "recall_at_1": float(r[1]),
            "recall_at_5": float(r[5]),
            "recall_at_10": float(r[10]),
            "map": float(m),
        })
    best = max(rows, key=lambda x: x["map"])
    at05 = next(x for x in rows if abs(x["alpha"] - 0.5) < 1e-9)
    return rows, best, at05


def evaluate_scenes(model, spec, index_path=None, device="cpu", size=224,
                    alpha_grid=ALPHA_GRID, batch_size=64, num_workers=0,
                    scene_data=None):
    """在 swap-aware 合成场景验证集上做完整 α 网格评测。

    图像用 float32 前向（不开 AMP），保证训练期与 evaluate.py 复评一致。
    """
    scene_data = scene_data or load_scene_eval(index_path)
    missing = [p for p in list(scene_data["g_paths"]) + list(scene_data["q_paths"])
               if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} 张合成场景图不存在，例如 {missing[0]}")

    transform = build_transform(size, spec["mean"], spec["std"], spec["interp"], train=False)
    g_emb = embed_image_paths(model, scene_data["g_paths"], transform, device=device,
                              batch_size=batch_size, num_workers=num_workers)
    v_emb = embed_image_paths(model, scene_data["q_paths"], transform, device=device,
                              batch_size=batch_size, num_workers=num_workers)

    import open_clip
    tokenizer = open_clip.get_tokenizer(spec["model_name"])
    uniq = scene_data["uniq_names"]
    name_emb = embed_text_names(model, tokenizer, uniq, device=device)
    name_idx = {n: i for i, n in enumerate(uniq)}
    t_emb = name_emb[[name_idx[n] for n in scene_data["names"]]]

    rows, best, at05 = sweep_eval(v_emb, t_emb, g_emb, scene_data["q2pos"], alpha_grid)
    labels = scene_data["labels"]
    return {
        "set": "scenes",
        "label_mode": labels["label_mode"],
        "n_query": int(len(v_emb)),
        "n_gallery": int(len(g_emb)),
        "embed_dim": int(v_emb.shape[1]),
        "internal_size": int(size),
        "alpha_grid": [float(a) for a in alpha_grid],
        "sweep": rows,
        "best_alpha_by_map": float(best["alpha"]),
        "best": best,
        "alpha_0.5": at05,
        "issues": list(labels["issues"]),
        "note": "本地合成场景验证集（96q/288g，swap-aware），非官方成绩",
    }