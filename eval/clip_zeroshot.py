# -*- coding: utf-8 -*-
"""E1b 本地零样例 CLIP 联调 + 融合权重 α 扫描（合成场景集，不联网、不上传）

目的
  官方样例数据未取得（赛题页的 Google Drive 链接在网页里只剩文本、无 href），
  先用仓库自带的 384 张合成场景图把“零样例 CLIP + 图文融合 + 指标复算”整条
  本地链路跑通，并给出 α 的初值参考。结论仅用于联调，不能当官方成绩。

口径（同赛题页 4.5）
  图像：RGB → 512×512 → float32 /255 → CHW，不做 mean/std
  文本：openai/clip-vit-base-patch32 分词，补齐 77，int32
  融合：q = α·v̂ + (1−α)·t̂；s = q·ĝ
  类名：SOP 路径前缀（bicycle_final/… → bicycle），与官方“给类名”一致

用法
  python eval/clip_zeroshot.py                      # 默认 scenes 集
  python eval/clip_zeroshot.py --alpha-grid 0,0.5,1
退出码 0 表示跑通。
"""
import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "hub"))
sys.path.insert(0, str(REPO / "eval"))
# 必须在 import transformers 之前设置，否则 HF 常量已按默认 ~/.cache 解析（本机无写权限）
os.environ.setdefault("HF_HOME", str(REPO.parent / ".hf_cache"))

import numpy as np                                             # noqa: E402
import torch                                                   # noqa: E402
from transformers import CLIPModel                             # noqa: E402

import recall as base
import recall_swapaware as sw                                          # noqa: E402
from e1_clip_encoders import MODEL_ID, GalleryEncoder, preprocess_image, tokenize  # noqa: E402


SOP_SUPER_ORDER = ["bicycle", "cabinet", "chair", "coffee_maker", "fan", "kettle",
                   "lamp", "mug", "sofa", "stapler", "table", "toaster"]


def class_name_map():
    """super_class_id → SOP 类别名。

    val_index 里 super 1..8 与“目录名字典序”完全一致（已核），9..12 按同一顺序
    推断；每次运行都用 val_index 反查，不一致直接报错，不静默用错类名。
    """
    m = {i + 1: n for i, n in enumerate(SOP_SUPER_ORDER)}
    v = json.loads((REPO / "data" / "splits" / "val_index.json")
                   .read_text(encoding="utf-8"))["queries"]
    for q in v:
        folder = q["query"]["path"].split("/")[0].replace("_final", "")
        sid = q["super_class_id"]
        if m.get(sid) != folder:
            raise SystemExit(f"super_class_id {sid} 实际是 {folder}，"
                             f"与字典序推断 {m.get(sid)} 不符，需人工核对")
    return m


def embed_images(enc, paths, batch=4):
    out = []
    for i in range(0, len(paths), batch):
        chunk = np.concatenate([preprocess_image(p) for p in paths[i:i + batch]], axis=0)
        with torch.no_grad():
            out.append(enc(torch.from_numpy(chunk)).numpy())
        print(f"\r  图像 {min(i + batch, len(paths))}/{len(paths)}", end="", flush=True)
    print()
    return np.concatenate(out, axis=0)


def embed_texts(clip, tokenizer, names, batch=16):
    out = []
    for i in range(0, len(names), batch):
        ids = np.concatenate([tokenize(n, tokenizer) for n in names[i:i + batch]], axis=0)
        with torch.no_grad():
            t = clip.text_model(input_ids=torch.from_numpy(ids))[1]
            t = torch.nn.functional.normalize(clip.text_projection(t), dim=-1)
        out.append(t.numpy())
    return np.concatenate(out, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="scenes", choices=["scenes"])
    ap.add_argument("--alpha-grid", default="0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1")
    ap.add_argument("--name", default="e01_clip512_synth_s0")
    ap.add_argument("--internal-size", type=int, choices=[224, 512])
    ap.add_argument("--clip-normalize", action="store_true")
    args = ap.parse_args()
    if not args.name or Path(args.name).name != args.name or args.name in (".", ".."):
        ap.error("invalid run name")

    run = REPO / "runs" / args.name


    records = json.loads(sw.DEFAULT_INDEX.read_text(encoding="utf-8"))["records"]
    labels = sw.build(records)
    for issue in labels["issues"]:
        print(issue)
    gallery, q2pos = labels["gallery"], labels["q2pos"]
    queries = [r["query"] for r in records]
    run.mkdir(parents=True, exist_ok=False)
    g_paths, q_paths = base.image_paths(args.set, gallery, queries)   # 已是磁盘绝对路径
    missing = [p for p in g_paths + q_paths if not Path(p).is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} 张图不存在，例如 {missing[0]}")

    print(f"[{args.set}] query {len(q_paths)} 条 | gallery {len(g_paths)} 张")
    clip = CLIPModel.from_pretrained(MODEL_ID).eval()
    from transformers import CLIPTokenizer
    tokenizer = CLIPTokenizer.from_pretrained(MODEL_ID)
    tokenizer.add_special_tokens({"cls_token": tokenizer.eos_token})

    genc = GalleryEncoder(clip, args.internal_size, args.clip_normalize).eval()
    print("提取 gallery 图像嵌入：")
    g_emb = embed_images(genc, g_paths)
    print("提取 query 图像嵌入：")
    v_emb = embed_images(genc, q_paths)
    cmap = class_name_map()
    names = [cmap[r["super_class_id"]] for r in records]
    print(f"类名样例：{sorted(set(names))}")
    t_emb = embed_texts(clip, tokenizer, names)

    np.savez_compressed(run / "features.npz", gallery=g_emb, query_image=v_emb,
                        query_text=t_emb, q2pos=np.array(q2pos, dtype=object),
                        gallery_paths=np.array(gallery, dtype=object),
                        query_paths=np.array(queries, dtype=object), names=np.array(names, dtype=object))

    grid = [float(x) for x in args.alpha_grid.split(",")]
    rows = []
    print(f"\n{'alpha':>5} {'R@1':>7} {'R@5':>7} {'R@10':>7} {'mAP':>7}")
    for a in grid:
        q = a * v_emb + (1 - a) * t_emb
        r = base.recall_at_k(q, g_emb, q2pos)
        m = base.map_at_all(q, g_emb, q2pos)
        rows.append({"alpha": a, "recall_at_1": r[1], "recall_at_5": r[5],
                     "recall_at_10": r[10], "map": m})
        print(f"{a:>5.1f} {r[1]:>7.4f} {r[5]:>7.4f} {r[10]:>7.4f} {m:>7.4f}")

    best = max(rows, key=lambda x: x["map"])
    out = {"set": args.set, "n_query": len(q2pos), "n_gallery": len(gallery),
           "model_id": MODEL_ID, "label_mode": labels["label_mode"],
           "internal_size": args.internal_size, "clip_normalize": args.clip_normalize,
           "note": "合成场景联调，非官方成绩；文本用 SOP 路径前缀类名",
           "sweep": rows, "best_alpha_by_map": best["alpha"]}
    (run / "alpha_sweep.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                          encoding="utf-8")
    (run / "结论.txt").write_text(
        f"零样例 CLIP-512 合成场景联调跑通；α={best['alpha']:.1f} 时 mAP 最高 "
        f"{best['map']:.4f}（R@1={best['recall_at_1']:.4f}）。仅联调，非官方成绩。\n",
        encoding="utf-8")
    print(f"\nα={best['alpha']:.1f} 时 mAP 最高 {best['map']:.4f}；写出 {run}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
