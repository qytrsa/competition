# -*- coding: utf-8 -*-
"""
eval/recall_swapaware.py — 兼容 swap_class_id 的合成场景索引加载（新口径）

背景
  旧 scenes_val_index.json 未记录"同款替换"图里实际贴入的实例。这些 swap 图
  被无条件并入 gallery，只能以负样本身份出现；若其内容属于另一条 query 的目标
  实例，该正样本就被漏标，|P_q| 偏小，Recall@K 和 mAP 均可能偏移，方向取决于排名。

新口径
  record 增加 swap_class_id 后，每张 gallery 图都有明确的"物体身份"：
    positive                 -> 身份 = query_class_id
    hard_neg_empty_scene     -> 身份 = None（物体缺席，不可能是任何 query 的正例）
    hard_neg_same_class_swap -> 身份 = swap_class_id
  q2pos 按身份归并，而不是只收 positive 路径。

旧索引仍可加载，但会打印警告并标 label_mode="legacy"，此时结果与 eval/recall.py
完全一致——只能用于联调，不得作为正确标注用于选模。

用法
  python eval/recall_swapaware.py --check
  python eval/recall_swapaware.py --index data/splits/scenes_val_index.json
  python eval/recall_swapaware.py --index <新索引> --mode oracle
"""
import argparse
import statistics
import json
import sys
from pathlib import Path

import numpy as np



REPO = Path(__file__).resolve().parent.parent
DEFAULT_INDEX = REPO / "data" / "splits" / "scenes_val_index.json"
DIM = 64


def build(records, dim_identity=True):
    """
    由 records 构建 gallery / q2pos / 身份表。

    返回 dict：
      gallery      list[str]  去重后的 gallery 相对路径，顺序即索引顺序
      query_ident  list[str]  每条 query 的目标实例
      q2pos        list[list[int]]
      gal_ident    list[str|None]
      label_mode   "swap_aware" | "legacy"
      issues       list[str]  身份冲突等数据问题
    """
    if not records:
        raise ValueError("empty scene index")
    known = {r["query_class_id"] for r in records}
    if any(type(x) not in (str, int) or not str(x).strip() for x in known):
        raise ValueError("invalid query_class_id")
    if any("swap_class_id" in r for r in records):
        for i, r in enumerate(records):
            x = r.get("swap_class_id")
            if type(x) not in (int, str) or x not in known or x == r["query_class_id"]:
                raise ValueError(f"record {i}: missing or invalid swap_class_id {x!r}")
    gallery, gid, ident = [], {}, {}
    issues = []

    def add(path, inst):
        if path not in gid:
            gid[path] = len(gallery)
            gallery.append(path)
            ident[path] = inst
            return
        prev = ident.get(path)
        if prev != inst:
            raise ValueError(f"同一路径被声明为两种身份：{path} 先 {prev} 后 {inst}")

    for r in records:
        add(r["positive"], r["query_class_id"])
        add(r["hard_neg_empty_scene"], None)
        add(r["hard_neg_same_class_swap"], r.get("swap_class_id"))

    has_swap_id = all("swap_class_id" in r for r in records)
    label_mode = "swap_aware" if has_swap_id else "legacy"

    if not has_swap_id:
        missing = sum(1 for r in records if "swap_class_id" not in r)
        issues.append(f"{missing}/{len(records)} 条记录缺少 swap_class_id，"
                      f"swap 图身份未知，此类图只能按负样本处理（旧口径）")

    gal_ident = [ident[p] for p in gallery]
    query_ident = [r["query_class_id"] for r in records]
    q2pos = [sorted(i for i, inst in enumerate(gal_ident) if inst == cid)
             for cid in query_ident]

    for i, pos in enumerate(q2pos):
        if not pos:
            issues.append(f"第 {i} 条 query 没有正例，判定为数据错误")

    return {"gallery": gallery, "query_ident": query_ident, "q2pos": q2pos,
            "gal_ident": gal_ident, "label_mode": label_mode, "issues": issues}


def oracle_embeddings(gal_ident, query_ident, seed=0, dim=DIM):
    """同身份共享向量；身份为 None 的图各给独立向量，保证不与任何正例冲突。"""
    rng = np.random.default_rng(seed)
    labels = sorted({x for x in list(gal_ident) + list(query_ident) if x is not None},
                    key=str)
    vec = {lab: rng.normal(size=dim) for lab in labels}
    g_rows, q_rows = [], []
    for inst in gal_ident:
        g_rows.append(vec[inst] if inst is not None else rng.normal(size=dim))
    for inst in query_ident:
        q_rows.append(vec[inst])
    return np.stack(q_rows), np.stack(g_rows)


def audit(index_path: Path) -> dict:
    d = json.loads(index_path.read_text(encoding="utf-8"))
    records = d.get("records", [])
    built = build(records)
    insts = sorted({r["query_class_id"] for r in records}, key=str)
    swap_cov = sum(1 for r in records if r.get("swap_class_id") is not None)
    self_swap = sum(1 for r in records
                    if r.get("swap_class_id") == r["query_class_id"])
    known = set(insts)
    off_target = sum(1 for r in records
                     if r.get("swap_class_id") is not None
                     and r["swap_class_id"] not in known)
    print(f"索引 {index_path.name}：records={len(records)} | "
          f"query 实例 {len(insts)} | gallery {len(built['gallery'])} | "
          f"label_mode={built['label_mode']}")
    print(f"swap_class_id 覆盖 {swap_cov}/{len(records)} | "
          f"自替换 {self_swap} | 指向非本批实例 {off_target}")
    for msg in built["issues"]:
        print(f"  [issue] {msg}")
    return built


def main():
    import recall as base
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    ap.add_argument("--mode", choices=["oracle"], default="oracle")
    ap.add_argument("--check", action="store_true", help="只审计字段完整性并退出")
    args = ap.parse_args()

    built = audit(args.index)
    if args.check:
        return 0
    if built["label_mode"] != "swap_aware":
        print("[警告] 索引仍是旧口径，结果与 eval/recall.py 等价，仅供联调。\n")

    q_emb, g_emb = oracle_embeddings(built["gal_ident"], built["query_ident"])
    r = base.recall_at_k(q_emb, g_emb, built["q2pos"])
    m = base.map_at_all(q_emb, g_emb, built["q2pos"])
    p_sizes = [len(p) for p in built["q2pos"]]
    print(f"正例数 min/中位/最大 = {min(p_sizes)}/"
          f"{statistics.median(p_sizes)}/{max(p_sizes)}")
    print(f"[oracle] Recall@1={r[1]:.4f} Recall@5={r[5]:.4f} "
          f"Recall@10={r[10]:.4f} mAP={m:.4f}")
    exp = {k: float(np.mean([min(k, n) / n for n in p_sizes])) for k in base.KS}
    ok = abs(m - 1.0) < 1e-9 and all(abs(r[k] - exp[k]) < 1e-6 for k in base.KS)
    print(f"[校验] 期望 R@1/5/10 = {exp[1]:.4f}/{exp[5]:.4f}/{exp[10]:.4f}，mAP=1.0 -> "
          f"{'吻合 ✓ 身份映射与 q2pos 一致' if ok else '不吻合 ✗ 需检查'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
