# -*- coding: utf-8 -*-
"""CLIP 图像编码 + 数据集 + 冻结策略，供 train.py / evaluate.py 共用。

R1 仅使用图像，直接缩放至 224 后执行 CLIP 标准化。未测比赛双路 512 输入。
"""
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

LAB = Path(__file__).resolve().parents[1]
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def load_index(path):
    return json.loads((LAB / path).read_text(encoding="utf-8"))


class CoilTrainDataset(torch.utils.data.Dataset):
    """训练集：默认把 224×224 图预解码进内存（约 650 MB），避免每步重复解码。

    实测单进程解码是训练瓶颈（5 步要 17.6 s），预载后每步只剩张量运算。
    """

    def __init__(self, records, size=224, cache=True):
        self.records = records
        self.size = size
        self._cache = None
        if cache:
            import numpy as np
            arr = np.empty((len(records), size, size, 3), dtype=np.uint8)
            for i, r in enumerate(records):
                im = Image.open(LAB / r["path"]).convert("RGB").resize((size, size))
                arr[i] = np.asarray(im, dtype=np.uint8)
            self._cache = arr
            print(f"   预载训练图片 {arr.shape} 到内存（{arr.nbytes / 1024 ** 2:.0f} MB）")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        r = self.records[i]
        if self._cache is not None:
            x = torch.from_numpy(self._cache[i]).permute(2, 0, 1).float().div_(255.0)
        else:
            img = Image.open(LAB / r["path"]).convert("RGB").resize((self.size, self.size))
            x = torch.from_numpy(np_float(img)).permute(2, 0, 1) / 255.0
        x = (x - torch.tensor(CLIP_MEAN)[:, None, None]) / torch.tensor(CLIP_STD)[:, None, None]
        return x, r["instance"]


def np_float(img):
    import numpy as np
    return np.asarray(img, dtype=np.float32).copy()


class EvalImageDataset(torch.utils.data.Dataset):
    def __init__(self, items, size=224):
        self.items = items
        self.size = size

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p = self.items[i]["path"]
        img = Image.open(LAB / p).convert("RGB").resize((self.size, self.size))
        x = torch.from_numpy(np_float(img)).permute(2, 0, 1) / 255.0
        x = (x - torch.tensor(CLIP_MEAN)[:, None, None]) / torch.tensor(CLIP_STD)[:, None, None]
        return x


class PKBatchSampler(torch.utils.data.Sampler):
    """每个 batch 抽 P 个实例 × K 个视角，保证 batch 内存在同实例正样本。"""

    def __init__(self, records, instances_per_batch=16, views_per_instance=4,
                 batches_per_epoch=None, seed=0):
        self.by_inst = {}
        for i, r in enumerate(records):
            self.by_inst.setdefault(r["instance"], []).append(i)
        self.p = instances_per_batch
        self.k = views_per_instance
        self.insts = sorted(self.by_inst)
        if len(self.insts) < self.p:
            raise SystemExit(f"训练实例 {len(self.insts)} 少于每 batch 实例数 {self.p}")
        n_img = len(records)
        self.n_batches = batches_per_epoch or max(1, round(n_img / (self.p * self.k)))
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return self.n_batches

    def __iter__(self):
        g = torch.Generator().manual_seed(self.seed + self.epoch)
        for _ in range(self.n_batches):
            insts = torch.randperm(len(self.insts), generator=g)[: self.p].tolist()
            batch = []
            for ii in insts:
                pool = self.by_inst[self.insts[ii]]
                pick = torch.randperm(len(pool), generator=g)[: min(self.k, len(pool))].tolist()
                batch.extend(pool[j] for j in pick)
            yield batch


class CLIPImageEncoder(nn.Module):
    """只用 CLIP 视觉塔 + 视觉投影层，输出 L2 归一化 512 维嵌入。"""

    def __init__(self, clip):
        super().__init__()
        self.clip = clip

    def forward(self, x):
        out = self.clip.vision_model(pixel_values=x, interpolate_pos_encoding=False)
        emb = self.clip.visual_projection(out.pooler_output)
        return F.normalize(emb, dim=-1)


def build_model(model_id="openai/clip-vit-base-patch32", local_files_only=True):
    from transformers import CLIPModel
    clip = CLIPModel.from_pretrained(model_id, local_files_only=local_files_only)
    return CLIPImageEncoder(clip).eval()


def apply_freeze_policy(model, exp):
    """按实验设置 requires_grad，并返回可训练参数名列表。

    A：全冻结（零样本，不训练）
    B：只训练视觉投影层 visual_projection
    C：训练视觉投影层 + 视觉塔最后一个 Transformer Block
    """
    for p in model.parameters():
        p.requires_grad = False
    if exp == "A":
        pass
    elif exp == "B":
        for p in model.clip.visual_projection.parameters():
            p.requires_grad = True
    elif exp == "C":
        for p in model.clip.visual_projection.parameters():
            p.requires_grad = True
        for p in model.clip.vision_model.encoder.layers[-1].parameters():
            p.requires_grad = True
    else:
        raise SystemExit(f"未知实验 {exp}")
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    return names


def param_fingerprint(model):
    """冻结参数的内容指纹，用于证实冻结层在训练后未被改动。"""
    import hashlib
    out = {}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            out[n] = hashlib.md5(p.detach().cpu().numpy().tobytes()).hexdigest()
    return out


def supervised_contrastive_loss(emb, labels, temperature=0.07):
    """实例级监督对比损失（SupCon 形式），正样本为同实例的其他图，排除自身。

    logits 里自身位置被置为 -inf，因此在乘以正样本掩码前必须先把它清零，
    否则 -inf * 0 会得到 nan（首版冒烟实验的 loss=nan 就是这个原因）。
    """
    sim = emb @ emb.t() / temperature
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


@torch.no_grad()
def embed_items(model, items, size=224, batch_size=64, device="cuda"):
    import numpy as np
    ds = EvalImageDataset(items, size)
    loader = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    feats = []
    for x in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            e = model(x)
        feats.append(e.float().cpu().numpy())
    return np.concatenate(feats, axis=0)
