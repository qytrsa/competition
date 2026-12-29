# -*- coding: utf-8 -*-
"""E4 训练/评测数据：SOP 训练清单、PK 采样、轻量增强与 swap-aware 场景读入。"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

from towers import LAB, REPO, e4s  # noqa: F401  (towers 已把 eval/ 加入 sys.path)

sys.path.insert(0, str(REPO / "eval"))
import recall as base                     # noqa: E402
import recall_swapaware as sw             # noqa: E402

PIL_TO_TV = {
    Image.NEAREST: T.InterpolationMode.NEAREST,
    Image.BILINEAR: T.InterpolationMode.BILINEAR,
    Image.BICUBIC: T.InterpolationMode.BICUBIC,
}


def resolve(path):
    p = Path(path)
    return p if p.is_absolute() else REPO / p


def load_sop_train(index_csv, sop_root):
    """读取 data/splits/train_index.csv，返回 (records, class_ids)。

    records 含绝对 path、instance(原始 class_id 字符串) 与 label(连续整数)。
    """
    index_csv, sop_root = resolve(index_csv), resolve(sop_root)
    with open(index_csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows or not {"class_id", "image_path"} <= set(rows[0]):
        raise ValueError(f"训练索引格式不对：{index_csv}")
    cids = sorted({r["class_id"] for r in rows},
                  key=lambda x: (0, int(x)) if x.isdigit() else (1, x))
    cid_to_idx = {c: i for i, c in enumerate(cids)}
    records = [{
        "path": str(sop_root / r["image_path"]),
        "instance": r["class_id"],
        "label": cid_to_idx[r["class_id"]],
    } for r in rows]
    return records, cids


def build_transform(size, mean, std, interp, train):
    """训练：轻量几何（随机裁剪 0.6–1.0 + 水平翻转）+ 光照抖动；
    评测/推理：直接 resize 到内部尺寸 + 该塔 mean/std，与 eval/e4_tower_screening.py 一致。
    """
    try:
        tv_interp = PIL_TO_TV[interp]
    except KeyError:
        tv_interp = T.InterpolationMode.BICUBIC
    if train:
        return T.Compose([
            T.RandomResizedCrop(size, scale=(0.6, 1.0), ratio=(0.9, 1.1),
                                interpolation=tv_interp),
            T.RandomHorizontalFlip(p=0.5),
            T.ToTensor(),
            T.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1, hue=0.02),
            T.Normalize(mean, std),
        ])
    return T.Compose([
        T.Resize((size, size), interpolation=tv_interp),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])


class SOPTrainDataset(Dataset):
    """SOP 训练图（在线解码 + 增强），返回 (tensor[3,H,W], label)。"""

    def __init__(self, records, transform):
        self.records = records
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        r = self.records[i]
        img = Image.open(r["path"]).convert("RGB")
        return self.transform(img), r["label"]


class ImagePathDataset(Dataset):
    """评测图集：按路径读图并套用评测 transform。"""

    def __init__(self, paths, transform):
        self.paths = list(paths)
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        return self.transform(img)


class PKBatchSampler(torch.utils.data.Sampler):
    """每个 batch 抽 P 个实例 × 每个实例最多 K 张图，保证 batch 内存在正样本对。

    实例图片不足 K 张时全部取出（batch 略小，但不会重复同一张图）。
    每个 epoch 用 seed+epoch 重新洗牌，可复现。
    """

    def __init__(self, records, instances_per_batch=16, views_per_instance=4,
                 batches_per_epoch=None, seed=0):
        if instances_per_batch < 2 or views_per_instance < 2:
            raise ValueError("PK 采样需要 P>=2 且 K>=2")
        self.by_inst = {}
        for i, r in enumerate(records):
            self.by_inst.setdefault(r["instance"], []).append(i)
        self.p = int(instances_per_batch)
        self.k = int(views_per_instance)
        self.insts = sorted(self.by_inst)
        if len(self.insts) < self.p:
            raise ValueError(f"训练实例 {len(self.insts)} 少于每 batch 实例数 {self.p}")
        n_img = len(records)
        self.n_batches = int(batches_per_epoch) if batches_per_epoch else max(
            1, round(n_img / (self.p * self.k)))
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __len__(self):
        return self.n_batches

    def __iter__(self):
        g = torch.Generator().manual_seed(self.seed + self.epoch)
        for _ in range(self.n_batches):
            insts = torch.randperm(len(self.insts), generator=g)[:self.p].tolist()
            batch = []
            for ii in insts:
                pool = self.by_inst[self.insts[ii]]
                take = min(self.k, len(pool))
                pick = torch.randperm(len(pool), generator=g)[:take].tolist()
                batch.extend(pool[j] for j in pick)
            yield batch


def load_scene_eval(index_path=None):
    """加载 swap-aware 合成场景验证集（96 query / 288 gallery）。

    返回 dict：records / labels / gallery / q2pos / q_paths / g_paths /
    names（每条 query 的类名）/ uniq_names。
    """
    index_path = resolve(index_path) if index_path else (
        REPO / "data" / "splits" / "scenes_val_index.json")
    d = json.loads(Path(index_path).read_text(encoding="utf-8"))
    records = d["records"]
    labels = sw.build(records)
    if labels["label_mode"] != "swap_aware":
        raise RuntimeError(
            "scenes_val_index.json 不是 swap_aware 口径，请先用修正后的 data/synth_scenes.py 重生成")
    if labels["issues"]:
        raise RuntimeError(f"场景索引存在问题：{labels['issues'][:3]}")
    gallery, q2pos = labels["gallery"], labels["q2pos"]
    queries = [r["query"] for r in records]
    g_paths, q_paths = base.image_paths("scenes", gallery, queries)
    cmap = e4s.class_name_map()
    names = [cmap[r["super_class_id"]] for r in records]
    uniq_names = sorted(set(names))
    return {
        "records": records,
        "labels": labels,
        "gallery": gallery,
        "q2pos": q2pos,
        "q_paths": list(q_paths),
        "g_paths": list(g_paths),
        "names": names,
        "uniq_names": uniq_names,
    }