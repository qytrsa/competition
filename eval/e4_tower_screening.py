# -*- coding: utf-8 -*-
"""E4 预备：候选图像塔零样本检索预筛（新 swap-aware 合成场景验证集）

背景
  E4 要筛 4–6 个图像塔候选、含 patch 大小对比；正式筛选定在 01/25。本脚本在
  修正标签后的 scenes_val_index.json（96 query / 288 gallery，正例按身份归并）
  上先做一轮零样本预筛，给 E4 提供精度锚点与候选排序。

口径
  外部输入：官方 512×512 RGB float32 ÷255（合成图本身即 512×512）。
  模型内部：每个塔使用自己预训练时的标准预处理——把 512 缩到内部尺寸（默认
  224，MobileCLIP 系列可加 --native-size 用 256），再做该塔的 mean/std 归一化。
  （与 12-29 两条无 mean/std 锚点不同：那时外部=内部口径，这里模拟了模型内部
  允许做预处理的真实部署形态。）
  融合：q = α·v̂ + (1−α)·t̂，α∈{0,0.1,…,1}；相似度余弦，排序用 eval/recall.py。
  标签：eval/recall_swapaware.py 的 swap_aware 口径（正例含同实例的 swap 图）。
  只做本地零样本预筛，不训练、不上传 AI Hub；数值仅合成集联调，非官方成绩。

用法
  python eval/e4_tower_screening.py                         # 6 个候选，内部 224
  python eval/e4_tower_screening.py --models vit_b32 --no-normalize   # 对照
  python eval/e4_tower_screening.py --models mobileclip2_s2 --native-size
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "eval"))

import recall as base                     # noqa: E402
import recall_swapaware as sw             # noqa: E402

INDEX = REPO / "data" / "splits" / "scenes_val_index.json"
SOP_SUPER_ORDER = ["bicycle", "cabinet", "chair", "coffee_maker", "fan", "kettle",
                   "lamp", "mug", "sofa", "stapler", "table", "toaster"]
ALPHA_GRID = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

# key -> (open_clip 模型名, 预训练 tag, 简短中文说明, 是否强制 QuickGELU)
CANDIDATES = {
    "vit_b32": ("ViT-B-32", "openai", "CLIP ViT-B/32（基线，patch 32）", True),
    "vit_b16": ("ViT-B-16", "openai", "CLIP ViT-B/16（同参数量，patch 16）", True),
    "siglip_b16": ("ViT-B-16-SigLIP", "webli", "SigLIP ViT-B/16（sigmoid 目标）", False),
    "mobileclip2_s0": ("MobileCLIP2-S0", "dfndr2b", "MobileCLIP2-S0（视觉 11.4M）", False),
    "mobileclip2_s2": ("MobileCLIP2-S2", "dfndr2b", "MobileCLIP2-S2（视觉 35.8M）", False),
    "mobileclip2_s3": ("MobileCLIP2-S3", "dfndr2b", "MobileCLIP2-S3（视觉 125.2M）", False),
}


def class_name_map():
    """super_class_id → SOP 类别名（与 eval/clip_zeroshot.py 同一套核对逻辑）。"""
    m = {i + 1: n for i, n in enumerate(SOP_SUPER_ORDER)}
    v = json.loads((REPO / "data" / "splits" / "val_index.json")
                   .read_text(encoding="utf-8"))["queries"]
    for q in v:
        folder = q["query"]["path"].split("/")[0].replace("_final", "")
        if m.get(q["super_class_id"]) != folder:
            raise SystemExit(f"super_class_id {q['super_class_id']} 实际是 {folder}，需人工核对类名")
    return m


def extract_preprocess(pre):
    """从 open_clip 返回的预处理 Compose 里取出 (原生尺寸, mean, std, 插值)。"""
    from torchvision import transforms as T
    native, mean, std, interp = None, (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), Image.BICUBIC
    for t in pre.transforms:
        if isinstance(t, T.Resize):
            native = int(t.size[0] if isinstance(t.size, (list, tuple)) else t.size)
            interp = {T.InterpolationMode.BICUBIC: Image.BICUBIC,
                      T.InterpolationMode.BILINEAR: Image.BILINEAR,
                      T.InterpolationMode.NEAREST: Image.NEAREST,
                      }.get(t.interpolation, Image.BICUBIC)
        elif isinstance(t, T.Normalize):
            mean, std = tuple(float(x) for x in t.mean), tuple(float(x) for x in t.std)
    if native is None:
        raise RuntimeError("未能从预处理里解析出缩放尺寸")
    return native, mean, std, interp


def preprocess_image(path, size, mean, std, interp):
    img = Image.open(path).convert("RGB").resize((size, size), interp)
    x = np.asarray(img, dtype=np.float32) / 255.0
    if any(m != 0.0 for m in mean) or any(s != 1.0 for s in std):
        x = (x - np.asarray(mean, dtype=np.float32)) / np.asarray(std, dtype=np.float32)
    return x.transpose(2, 0, 1)


def embed_images(model, paths, size, mean, std, interp, batch=8):
    import torch
    import torch.nn.functional as F
    out = []
    for i in range(0, len(paths), batch):
        chunk = np.stack([preprocess_image(p, size, mean, std, interp)
                          for p in paths[i:i + batch]], axis=0)
        with torch.inference_mode():
            e = model.encode_image(torch.from_numpy(chunk))
            e = F.normalize(e, dim=-1)
        out.append(e.numpy().astype(np.float32))
        print(f"\r  图像 {min(i + batch, len(paths))}/{len(paths)}", end="", flush=True)
    print()
    return np.concatenate(out, axis=0)


def embed_texts(model, tokenizer, names):
    import torch
    import torch.nn.functional as F
    with torch.inference_mode():
        tokens = tokenizer(names)
        t = F.normalize(model.encode_text(tokens), dim=-1)
    return t.numpy().astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", choices=list(CANDIDATES), default=list(CANDIDATES))
    ap.add_argument("--internal-size", type=int, default=224)
    ap.add_argument("--native-size", action="store_true",
                    help="忽略 --internal-size，用各塔预训练原生尺寸（MobileCLIP 256 / ViT 224）")
    ap.add_argument("--no-normalize", action="store_true",
                    help="对照：关掉 mean/std（与 12-29 无归一化锚点同口径）")
    ap.add_argument("--name", default="e4_prescreen_1229")
    ap.add_argument("--alpha-grid", default=",".join(str(a) for a in ALPHA_GRID))
    args = ap.parse_args()

    import open_clip
    import torch
    torch.set_num_threads(max(1, torch.get_num_threads()))

    d = json.loads(INDEX.read_text(encoding="utf-8"))
    records = d["records"]
    labels = sw.build(records)
    if labels["label_mode"] != "swap_aware":
        raise SystemExit("索引不是 swap_aware，请先用修正后的生成器重生成 scenes_val_index.json")
    gallery, q2pos = labels["gallery"], labels["q2pos"]
    queries = [r["query"] for r in records]
    g_paths, q_paths = base.image_paths("scenes", gallery, queries)
    missing = [p for p in list(g_paths) + list(q_paths) if not Path(p).is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} 张图不存在，例如 {missing[0]}")
    cmap = class_name_map()
    names = [cmap[r["super_class_id"]] for r in records]
    uniq_names = sorted(set(names))
    p_sizes = [len(p) for p in q2pos]
    print(f"[data] query {len(q_paths)} | gallery {len(g_paths)} | 正例数 min/中位/max = "
          f"{min(p_sizes)}/{statistics.median(p_sizes)}/{max(p_sizes)} | 类名 {len(uniq_names)} 个")

    grid = [float(x) for x in args.alpha_grid.split(",")]
    run_dir = REPO / "runs" / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    summary_path = run_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}

    for key in args.models:
        model_name, tag, desc, quick_gelu = CANDIDATES[key]
        print(f"\n=== {key}: {model_name} / {tag} — {desc} ===")
        t0 = time.time()
        # openai 权重的 MLP 是 QuickGELU；必须显式 force_quick_gelu，否则默认 GELU 会算错
        model, _, pre = open_clip.create_model_and_transforms(
            model_name, pretrained=tag, device="cpu", force_quick_gelu=quick_gelu)
        model.eval()
        native, mean, std, interp = extract_preprocess(pre)
        if args.no_normalize:
            mean, std = (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)
        size = native if args.native_size else args.internal_size
        n_vis = sum(p.numel() for p in model.visual.parameters())
        n_all = sum(p.numel() for p in model.parameters())
        embed_dim = int(getattr(model, "embed_dim"))
        print(f"  原生尺寸 {native} | 内部尺寸 {size} | mean={tuple(round(x,4) for x in mean)} "
              f"std={tuple(round(x,4) for x in std)} | 视觉参数 {n_vis/1e6:.1f}M / 总 {n_all/1e6:.1f}M | D={embed_dim} | 载入 {time.time()-t0:.1f}s")

        # CPU 单图前向延迟代理（只作相对参考，不代表设备时延）
        with torch.inference_mode():
            x1 = torch.zeros(1, 3, size, size)
            model.encode_image(x1)
            ts = []
            for _ in range(5):
                t1 = time.perf_counter()
                model.encode_image(x1)
                ts.append((time.perf_counter() - t1) * 1000.0)
        lat_ms = float(statistics.median(ts))

        print("  提取 gallery 图像嵌入：")
        g_emb = embed_images(model, g_paths, size, mean, std, interp)
        print("  提取 query 图像嵌入：")
        v_emb = embed_images(model, q_paths, size, mean, std, interp)
        tokenizer = open_clip.get_tokenizer(model_name)
        name_emb = embed_texts(model, tokenizer, uniq_names)
        name_idx = {n: i for i, n in enumerate(uniq_names)}
        t_emb = name_emb[[name_idx[n] for n in names]]

        rows = []
        for a in grid:
            q = a * v_emb + (1 - a) * t_emb
            r = base.recall_at_k(q, g_emb, q2pos, ks=(1, 5, 10))
            m = base.map_at_all(q, g_emb, q2pos)
            rows.append({"alpha": a, "recall_at_1": r[1], "recall_at_5": r[5],
                         "recall_at_10": r[10], "map": m})
        best = max(rows, key=lambda x: x["map"])
        at05 = next(x for x in rows if abs(x["alpha"] - 0.5) < 1e-9)

        out = {
            "key": key, "model_name": model_name, "pretrained": tag, "desc": desc,
            "set": "scenes", "label_mode": labels["label_mode"],
            "n_query": len(q_paths), "n_gallery": len(g_paths),
            "embed_dim": embed_dim, "vision_params_m": round(n_vis / 1e6, 2),
            "total_params_m": round(n_all / 1e6, 2),
            "native_size": native, "internal_size": size,
            "mean": list(mean), "std": list(std),
            "no_normalize": args.no_normalize,
            "cpu_ms_per_image_batch1": round(lat_ms, 2),
            "note": "本地零样本预筛，非官方成绩；cpu_ms 仅为本地 CPU 单图前向中位数，非设备时延",
            "sweep": rows, "best_alpha_by_map": best["alpha"],
            "best": best, "alpha_0.5": at05,
        }
        tag_name = key + ("_raw" if args.no_normalize else "") + (f"_{size}" if args.native_size or args.internal_size != 224 else "")
        (run_dir / f"alpha_sweep_{tag_name}.json").write_text(
            json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        np.savez_compressed(run_dir / f"features_{tag_name}.npz",
                            gallery=g_emb, query_image=v_emb, query_text=t_emb,
                            q2pos=np.array(q2pos, dtype=object))
        summary[tag_name] = {k: out[k] for k in (
            "key", "model_name", "pretrained", "desc", "embed_dim", "vision_params_m",
            "total_params_m", "native_size", "internal_size", "mean", "std", "no_normalize",
            "cpu_ms_per_image_batch1", "best_alpha_by_map", "best", "alpha_0.5")}
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

        print(f"\n  {'alpha':>5} {'R@1':>7} {'R@5':>7} {'R@10':>7} {'mAP':>7}")
        for r in rows:
            print(f"  {r['alpha']:>5.1f} {r['recall_at_1']:>7.4f} {r['recall_at_5']:>7.4f} "
                  f"{r['recall_at_10']:>7.4f} {r['map']:>7.4f}")
        print(f"  -> 最佳 α={best['alpha']:.1f}  mAP={best['map']:.4f}  R@1={best['recall_at_1']:.4f}  "
              f"R@10={best['recall_at_10']:.4f} | α=0.5 mAP={at05['map']:.4f} | CPU {lat_ms:.1f} ms/图")

    print("\n=== 汇总（按最佳 mAP 降序）===")
    items = sorted(summary.items(), key=lambda kv: -kv[1]["best"]["map"])
    print(f"{'run':<30} {'visM':>6} {'D':>4} {'size':>4} {'bestA':>5} {'R@1':>6} {'R@5':>6} {'R@10':>6} {'mAP':>6} {'ms':>6}")
    for name, s in items:
        b = s["best"]
        print(f"{name:<30} {s['vision_params_m']:>6.1f} {s['embed_dim']:>4} {s['internal_size']:>4} "
              f"{b['alpha']:>5.1f} {b['recall_at_1']:>6.4f} {b['recall_at_5']:>6.4f} "
              f"{b['recall_at_10']:>6.4f} {b['map']:>6.4f} {s['cpu_ms_per_image_batch1']:>6.1f}")
    print(f"\n结果写出 {run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())