# -*- coding: utf-8 -*-
"""E4 候选图像塔公共模块：open_clip 构建、预处理口径、冻结策略、损失与权重存取。

候选表、预处理解析与类名映射直接复用 eval/e4_tower_screening.py，保证这里
的训练/复评与 12-29 零样本预筛完全同一口径（内部 224、各塔标准 mean/std）。
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

LAB = Path(__file__).resolve().parents[1]      # train/e04_image_towers
REPO = LAB.parents[1]                          # 仓库根目录
sys.path.insert(0, str(REPO / "eval"))

import e4_tower_screening as e4s               # noqa: E402

CANDIDATES = e4s.CANDIDATES
ALPHA_GRID = list(e4s.ALPHA_GRID)
POLICIES = ("proj", "last_block", "full")


def build_model(key, device="cpu", pretrained=True):
    """按 E4 候选表构建 open_clip 模型，返回 (model, spec)。

    spec["interp"] 保留 PIL 插值枚举（内存中供 transforms 使用）；
    写 JSON 时用 spec_to_jsonable()。
    """
    if key not in CANDIDATES:
        raise SystemExit(f"未知候选 {key}; 可选 {list(CANDIDATES)}")
    import open_clip

    model_name, tag, desc, quick_gelu = CANDIDATES[key]
    model, _, pre = open_clip.create_model_and_transforms(
        model_name,
        pretrained=(tag if pretrained else None),
        device=device,
        force_quick_gelu=quick_gelu,
    )
    native, mean, std, interp = e4s.extract_preprocess(pre)
    spec = {
        "key": key,
        "model_name": model_name,
        "pretrained": tag if pretrained else None,
        "desc": desc,
        "quick_gelu": bool(quick_gelu),
        "embed_dim": int(getattr(model, "embed_dim")),
        "native_size": int(native),
        "mean": [float(x) for x in mean],
        "std": [float(x) for x in std],
        "interp": interp,
    }
    return model, spec


def spec_to_jsonable(spec):
    out = dict(spec)
    interp = out.get("interp")
    out["interp"] = getattr(interp, "name", str(interp))
    out["mean"] = [float(x) for x in out["mean"]]
    out["std"] = [float(x) for x in out["std"]]
    return out


def _names_with_prefix(model, prefix):
    if prefix.endswith("."):
        return [n for n, _ in model.named_parameters() if n.startswith(prefix)]
    return [n for n, _ in model.named_parameters()
            if n == prefix or n.startswith(prefix + ".")]


def freeze_groups(model):
    """返回与具体结构无关的两组参数名：head（投影/池化头）与 last_block（末块）。

    兼容三类视觉塔：
      - SigLIP (TimmModel + timm VisionTransformer): head=trunk.attn_pool,
        last_block=trunk.blocks[-1] + trunk.norm
      - MobileCLIP2 (TimmModel + timm FastVit): head=trunk.head,
        last_block=trunk.stages[-1].blocks[-1]
      - CLIP ViT (open_clip VisionTransformer): head=visual.proj,
        last_block=transformer.resblocks[-1] + ln_post
    另：若 TimmModel 的适配器 head（visual.head）非空，则并入 head。
    """
    vis = model.visual
    head, last = [], []
    names = {n for n, _ in model.named_parameters()}

    if hasattr(vis, "trunk"):
        trunk = vis.trunk
        head += _names_with_prefix(model, "visual.head")
        if hasattr(trunk, "attn_pool"):
            # SigLIP：attention pooling 内含投影
            head += _names_with_prefix(model, "visual.trunk.attn_pool")
            last += _names_with_prefix(model, "visual.trunk.norm")
        if hasattr(trunk, "head"):
            # MobileCLIP2 (FastVit)：trunk.head 内含 Linear 投影（fc）
            head += _names_with_prefix(model, "visual.trunk.head")
        if hasattr(trunk, "blocks") and len(trunk.blocks) > 0:
            last += _names_with_prefix(model, f"visual.trunk.blocks.{len(trunk.blocks) - 1}")
        elif hasattr(trunk, "stages") and len(trunk.stages) > 0:
            si = len(trunk.stages) - 1
            blocks = getattr(trunk.stages[-1], "blocks", None)
            if blocks is None or len(blocks) == 0:
                raise RuntimeError("视觉塔最后一个 stage 没有 blocks，需更新 freeze_groups")
            last += _names_with_prefix(model, f"visual.trunk.stages.{si}.blocks.{len(blocks) - 1}")
        else:
            raise RuntimeError("未能定位视觉塔最后一个 block")
    elif hasattr(vis, "transformer") and hasattr(vis.transformer, "resblocks"):
        if "visual.proj" in names:
            head += ["visual.proj"]
        rb = vis.transformer.resblocks
        if len(rb) == 0:
            raise RuntimeError("视觉塔没有 transformer block")
        last += _names_with_prefix(model, f"visual.transformer.resblocks.{len(rb) - 1}")
        last += _names_with_prefix(model, "visual.ln_post")
    else:
        raise RuntimeError(f"未识别的视觉塔结构：{type(vis).__name__}")

    head = sorted(set(head))
    last = sorted(set(last) - set(head))
    if not head:
        raise RuntimeError("freeze_groups 未找到投影/池化头参数")
    if not last:
        raise RuntimeError("freeze_groups 未找到最后一个 block 参数")
    return {"head": head, "last_block": last}


def apply_freeze_policy(model, policy):
    """按策略设置 requires_grad 并返回可训练参数名列表。

    proj       : 只训练投影/池化头
    last_block : 训练投影/池化头 + 最后一个 block
    full       : 视觉塔全量解冻（文本塔始终冻结）
    """
    if policy not in POLICIES:
        raise SystemExit(f"未知冻结策略 {policy}; 可选 {POLICIES}")
    for p in model.parameters():
        p.requires_grad = False
    groups = freeze_groups(model)
    if policy == "proj":
        selected = set(groups["head"])
    elif policy == "last_block":
        selected = set(groups["head"]) | set(groups["last_block"])
    else:
        selected = {n for n, _ in model.named_parameters() if n.startswith("visual.")}
    for n, p in model.named_parameters():
        if n in selected:
            p.requires_grad = True
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    if not names:
        raise RuntimeError(f"策略 {policy} 没有可训练参数")
    return names


def lr_param_groups(model, lr_head, lr_last_block):
    """把可训练参数分成 head 与其他（last_block/full），分别给学习率。"""
    head_names = set(freeze_groups(model)["head"])
    p_head, p_rest = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (p_head if n in head_names else p_rest).append(p)
    groups = []
    if p_head:
        groups.append({"params": p_head, "lr": float(lr_head)})
    if p_rest:
        groups.append({"params": p_rest, "lr": float(lr_last_block)})
    if not groups:
        raise RuntimeError("没有可训练参数")
    return groups


def set_frozen_bn_eval(model):
    """冻结的 BatchNorm 保持 eval，避免 running stats 在微调时漂移。"""
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            if not any(p.requires_grad for p in m.parameters()):
                m.eval()


def param_fingerprint(model):
    """冻结参数的内容指纹，用于证实冻结层在训练后未被改动。"""
    out = {}
    for n, p in model.named_parameters():
        if p.requires_grad:
            continue
        arr = p.detach().cpu().contiguous().numpy()
        out[n] = hashlib.md5(arr.tobytes()).hexdigest()
    return out


def supervised_contrastive_loss(emb, labels, temperature=0.07):
    """实例级监督对比损失（SupCon），正样本为同实例的其他图，排除自身。

    自身位置在 masked_fill(-inf) 后必须先清零再乘正样本掩码，否则 -inf * 0 = nan。
    """
    if emb.ndim != 2 or emb.shape[0] != labels.shape[0]:
        raise ValueError("emb/labels 形状不匹配")
    sim = emb @ emb.t() / float(temperature)
    n = emb.shape[0]
    eye = torch.eye(n, dtype=torch.bool, device=emb.device)
    pos_mask = (labels[:, None] == labels[None, :]) & ~eye
    logits = sim.masked_fill(eye, float("-inf"))
    log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    log_prob = log_prob.masked_fill(eye, 0.0)
    n_pos = pos_mask.sum(1)
    valid = n_pos > 0
    if not valid.any():
        raise RuntimeError("batch 内没有正样本对")
    mean_log_prob = (log_prob * pos_mask).sum(1)[valid] / n_pos[valid]
    return -mean_log_prob.mean()


def save_trainable_checkpoint(path, model, meta):
    """保存可训练参数 + 全部 buffer（BN running stats 等）与基础元信息。

    只存可训练参数会导致 MobileCLIP2 这类带 BN 的塔复评时与训练期指标不一致，
    因此同时保存 buffers；全量仍可被 torch.load(weights_only=True) 读取。
    """
    payload = dict(meta)
    payload["state"] = {
        n: p.detach().cpu().clone()
        for n, p in model.named_parameters() if p.requires_grad
    }
    payload["buffers"] = {
        n: b.detach().cpu().clone()
        for n, b in model.named_buffers() if b is not None
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    return path


def load_trainable_checkpoint(model, path, device="cpu"):
    """按当前冻结策略把可训练权重载入 model，参数键必须严格一致。"""
    blob = torch.load(path, map_location=device, weights_only=True)
    state = blob.get("state", {})
    expected = {n for n, p in model.named_parameters() if p.requires_grad}
    if set(state) != expected:
        missing = sorted(expected - set(state))[:5]
        extra = sorted(set(state) - expected)[:5]
        raise ValueError(
            f"checkpoint 可训练参数与当前策略不一致：missing={missing} extra={extra}")
    res = model.load_state_dict(state, strict=False)
    if res.unexpected_keys:
        raise ValueError(f"checkpoint 含未知参数：{res.unexpected_keys[:5]}")
    buffers = blob.get("buffers", {})
    if buffers:
        model_buffers = dict(model.named_buffers())
        unexpected = [k for k in buffers if k not in model_buffers]
        if unexpected:
            raise ValueError(f"checkpoint 含未知 buffer：{unexpected[:5]}")
        for n, v in buffers.items():
            buf = model_buffers[n]
            if buf is None:
                continue
            if tuple(buf.shape) != tuple(v.shape):
                raise ValueError(f"buffer 形状不一致：{n} {tuple(buf.shape)} vs {tuple(v.shape)}")
            buf.copy_(v.to(device=buf.device, dtype=buf.dtype))
    return blob