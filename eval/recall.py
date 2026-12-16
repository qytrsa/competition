# -*- coding: utf-8 -*-
"""
eval/recall.py — 检索指标复算与数据管道基线测试

指标口径严格对齐 2027 Track 1 官方定义（见实施文档附录 B）：
  Recall@K = (1/|Q|) * Σ_q |{positives of q in top-K}| / |P_q|      K ∈ {1,5,10}
  AP_q     = (1/|P_q|) * Σ_k Precision@k * rel_q(k)，mAP = mean(AP_q)

三种嵌入模式做管道自检：
  random  随机向量。期望 Recall@K ≈ K/|G|（口径正确的粗检）
  oracle  同实例所有图共享一个随机向量。若评测代码正确，
          mAP 必为 1.0；Recall@K 必为 mean(min(K,|P_q|)/|P_q|)，
          仅当每条 query 只有 1 个正样本时 Recall@1 才等于 1.0
          —— 多正样本下 mAP=1.0 是决定性校验，Recall@1=1.0 不成立
  pixel   朴素均值 RGB（8x8 下采样）真实图像基线，观察背景偏差

用法：
  python eval/recall.py --set whitebg --mode random
  python eval/recall.py --set scenes  --mode oracle
  python eval/recall.py --set scenes  --mode pixel
"""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "data"
KS = (1, 5, 10)
SEED = 0


# ---------- 指标（附录 B 原样实现） ----------

def _rank(q_emb, g_emb, q2pos):
    if (q_emb.ndim != 2 or g_emb.ndim != 2 or q_emb.shape[1] != g_emb.shape[1]
            or not len(q_emb) or len(q2pos) != len(q_emb)):
        raise ValueError("invalid feature dimensions or query count")
    for row in q2pos:
        if (not len(row) or len(set(row)) != len(row)
                or min(row) < 0 or max(row) >= len(g_emb)):
            raise ValueError("invalid positive indices")
    for x in (q_emb, g_emb):
        norms = np.linalg.norm(x, axis=1)
        if not np.isfinite(norms).all() or np.any(norms == 0):
            raise ValueError("cosine similarity needs finite nonzero embeddings")
    q = q_emb / np.linalg.norm(q_emb, axis=1, keepdims=True)
    g = g_emb / np.linalg.norm(g_emb, axis=1, keepdims=True)
    sim = q @ g.T
    order = np.argsort(-sim, axis=1)
    return order


def recall_at_k(q_emb, g_emb, q2pos, ks=KS):
    order = _rank(q_emb, g_emb, q2pos)
    out = {}
    for k in ks:
        hit = [len(set(order[i, :k]) & set(q2pos[i])) / len(q2pos[i])
               for i in range(len(q2pos))]
        out[k] = float(np.mean(hit))
    return out


def map_at_all(q_emb, g_emb, q2pos):
    order = _rank(q_emb, g_emb, q2pos)
    aps = []
    for i, pos in enumerate(q2pos):
        pos = set(pos)
        hits, ap = 0, 0.0
        for k, g_idx in enumerate(order[i], start=1):
            if g_idx in pos:
                hits += 1
                ap += hits / k          # Precision@k * rel(k)
        aps.append(ap / len(pos))
    return float(np.mean(aps))


# ---------- 索引加载 ----------

def load_whitebg():
    """SOP 白底集：gallery 为 451 张去重图，query 为 32 条。"""
    d = json.loads((DATA / "splits" / "q2pos.json").read_text(encoding="utf-8"))
    return d["gallery"], d["q2pos"], None, None


def load_scenes():
    """Load scene labels with strict swap validation and explicit legacy warnings."""
    import warnings
    from recall_swapaware import build
    recs = json.loads((DATA / "splits" / "scenes_val_index.json").read_text(encoding="utf-8"))["records"]
    labels = build(recs)
    for issue in labels["issues"]:
        warnings.warn(issue, stacklevel=2)
    by_inst = {}
    for r in recs:
        by_inst.setdefault(r["query_class_id"], []).append(r)
    return labels["gallery"], labels["q2pos"], [r["query"] for r in recs], by_inst


def load_index(set_name):
    return load_whitebg() if set_name == "whitebg" else load_scenes()


# ---------- 嵌入构造 ----------

def image_paths(set_name, gallery, queries):
    """把相对路径映射到磁盘绝对路径（合成集图像在 splits/ 下有实体文件）。"""
    if set_name != "scenes":
        return None, None
    base = DATA / "splits"
    g_paths = [base / p.split("/", 1)[1] for p in gallery]
    q_paths = [base / p.split("/", 1)[1] for p in queries]
    return g_paths, q_paths


def make_embeddings(set_name, mode, gallery, q2pos, queries, by_inst):
    n_g, n_q = len(gallery), len(q2pos)
    rng = np.random.default_rng(SEED)
    dim = 64

    if mode == "random":
        return rng.normal(size=(n_q, dim)), rng.normal(size=(n_g, dim))

    if mode == "oracle":
        # 同实例共享向量：若评测代码正确，正样本必然排在所有负样本之前
        inst_of_g, inst_of_q = {}, {}
        if set_name == "whitebg":
            d = json.loads((DATA / "splits" / "val_index.json").read_text(encoding="utf-8"))
            g_idx = {p: i for i, p in enumerate(gallery)}
            for qi, v in enumerate(d["queries"]):
                inst_of_q[qi] = v["query_class_id"]
                for p in v["positives"]:
                    inst_of_g[g_idx[p]] = v["query_class_id"]
        else:
            recs = json.loads(
                (DATA / "splits" / "scenes_val_index.json").read_text(encoding="utf-8")
            )["records"]
            g_idx = {p: i for i, p in enumerate(gallery)}
            for qi, r in enumerate(recs):
                inst_of_q[qi] = r["query_class_id"]
                inst_of_g[g_idx[r["positive"]]] = r["query_class_id"]
                inst_of_g[g_idx[r["hard_neg_empty_scene"]]] = f"empty_{r['id']}"
                inst_of_g[g_idx[r["hard_neg_same_class_swap"]]] = r.get("swap_class_id", f"swap_{r['id']}")

        # 未归入任何实例的 gallery 图（干扰图等）各给独立标签，保证不与正样本冲突
        for i in range(n_g):
            inst_of_g.setdefault(i, f"g_{i}")

        insts = sorted(set(inst_of_g.values()) | set(inst_of_q.values()),
                       key=lambda x: str(x))
        vec = {s: rng.normal(size=dim) for s in insts}
        q_emb = np.stack([vec[inst_of_q[i]] for i in range(n_q)])
        g_emb = np.stack([vec[inst_of_g[i]] for i in range(n_g)])
        return q_emb, g_emb

    if mode == "pixel":
        from PIL import Image
        g_paths, q_paths = image_paths(set_name, gallery, queries)
        if g_paths is None:
            raise SystemExit("pixel 模式仅支持 scenes 集（whitebg query 无实体文件）")

        def feat(path):
            im = Image.open(path).convert("RGB").resize((8, 8))
            v = np.asarray(im, dtype=np.float32).ravel()
            return v / (np.linalg.norm(v) + 1e-9)

        g_emb = np.stack([feat(p) for p in g_paths])
        q_emb = np.stack([feat(p) for p in q_paths])
        return q_emb, g_emb

    raise SystemExit(f"未知模式 {mode}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["whitebg", "scenes"], required=True)
    ap.add_argument("--mode", choices=["random", "oracle", "pixel"], required=True)
    args = ap.parse_args()

    gallery, q2pos, queries, by_inst = load_index(args.set)
    print(f"[{args.set}] query {len(q2pos)} 条 | gallery {len(gallery)} 张 | "
          f"平均每 query 正样本 {np.mean([len(p) for p in q2pos]):.2f} 个")

    q_emb, g_emb = make_embeddings(
        args.set, args.mode, gallery, q2pos, queries, by_inst)

    r = recall_at_k(q_emb, g_emb, q2pos)
    m = map_at_all(q_emb, g_emb, q2pos)
    print(f"[{args.mode}] Recall@1={r[1]:.4f}  Recall@5={r[5]:.4f}  "
          f"Recall@10={r[10]:.4f}  mAP={m:.4f}")

    if args.mode == "random":
        print(f"[期望] 随机基线 Recall@K ≈ K/|G| = "
              f"{1/len(gallery):.4f}/{5/len(gallery):.4f}/{10/len(gallery):.4f}")
    if args.mode == "oracle":
        # oracle 期望值：每个 query 的正样本全部共享一个向量，
        # 因此前 |P_q| 名全是正样本 -> Recall@K 期望 = min(K,|P|)/|P|，mAP 期望 = 1
        exp = {k: float(np.mean([min(k, len(p)) / len(p) for p in q2pos]))
               for k in KS}
        ok = abs(m - 1.0) < 1e-9 and all(abs(r[k] - exp[k]) < 1e-6 for k in KS)
        print(f"[校验] oracle 期望 Recall@1/5/10 = "
              f"{exp[1]:.4f}/{exp[5]:.4f}/{exp[10]:.4f}, mAP=1.0 -> "
              f"{'全部吻合 ✓ 当前标签下计算吻合' if ok else '不吻合 ✗ 管道有 bug'}")
        return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
