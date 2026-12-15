# -*- coding: utf-8 -*-
"""
E7 路径三：合成"同场景挖空"难负样本（第一版，白底阈值抠图）

原理：SOP 商品图背景接近纯白。对正样本图，把近白色区域视为背景，
非白区域视为物体掩码；用背景纹理（边缘填充/镜像）填补物体区域，
得到"同一场景但物体被挖掉"的难负样本。

产物：data/splits/synth_hard_neg.json（挖空图索引 + 生成参数），
运行时按索引从 raw 目录读取，不复制原图。

局限与改进方向：
  - 白底阈值对浅色物体会失效（掩码过小），此时跳过并记录；
  - 后续接自采数据时改用 rembg / SAM 生成真掩码，本脚本接口不变。
"""
import argparse
import json
import numpy as np
from PIL import Image, ImageFilter
from pathlib import Path

SPLIT_DIR = Path(__file__).resolve().parent / "splits"
DEFAULT_SOP_ROOT = Path(__file__).resolve().parent / "raw" / "Stanford_Online_Products"


def object_mask(img: Image.Image, thresh: int = 235):
    """近白背景 -> 物体掩码（True 为物体）。"""
    arr = np.asarray(img.convert("L"))
    return arr < thresh


def inpaint_background(img: Image.Image, mask, blur: int = 7):
    """用物体区域的膨胀邻域背景填补（简易 inpaint：高斯模糊整图后回填物体区）。"""
    blurred = img.filter(ImageFilter.GaussianBlur(blur))
    mask_img = Image.fromarray((mask * 255).astype(np.uint8))
    # 物体区用模糊图覆盖，模拟"物体消失后仅剩场景"
    return Image.composite(blurred, img, mask_img)


def dig_hole(img: Image.Image, thresh: int = 235, min_ratio: float = 0.02):
    mask = object_mask(img, thresh)
    ratio = float(mask.mean())
    if ratio < min_ratio:
        return None, ratio  # 物体太小/浅色，抠图不可靠，跳过
    return inpaint_background(img, mask), ratio


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sop-root", type=Path, default=DEFAULT_SOP_ROOT)
    ap.add_argument("--val-index", type=Path, default=SPLIT_DIR / "val_index.json")
    ap.add_argument("--out", type=Path, default=SPLIT_DIR / "synth_hard_neg.json")
    ap.add_argument("--per-query", type=int, default=2, help="每条 query 挖空的正样本张数")
    ap.add_argument("--thresh", type=int, default=235)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import random
    rng = random.Random(args.seed)
    val = json.loads(args.val_index.read_text(encoding="utf-8"))

    records, skipped = [], 0
    for v in val["queries"]:
        picks = rng.sample(v["positives"], min(args.per_query, len(v["positives"])))
        for p in picks:
            src = args.sop_root / p
            if not src.exists():
                skipped += 1
                continue
            img = Image.open(src)
            dug, ratio = dig_hole(img, thresh=args.thresh)
            if dug is None:
                skipped += 1
                continue
            # 校验产物写盘（合成图属于"生成数据"，允许落盘到 splits/synth_preview 供人工抽查）
            out_dir = SPLIT_DIR / "synth_preview"
            out_dir.mkdir(exist_ok=True)
            name = Path(p).stem + "_dug.jpg"
            dug.save(out_dir / name, quality=90)
            records.append(
                {
                    "source_path": p,
                    "synth_file": str(out_dir / name),
                    "query_class_id": v["query_class_id"],
                    "mask_ratio": round(ratio, 4),
                    "thresh": args.thresh,
                }
            )

    meta = {
        "note": "挖空难负第一版（白底阈值抠图）；评测时按 synth_file 读取并入 gallery",
        "n_generated": len(records),
        "n_skipped": skipped,
        "seed": args.seed,
    }
    args.out.write_text(
        json.dumps({"meta": meta, "records": records}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[synth] 生成 {len(records)} 张挖空难负，跳过 {skipped} 张 -> {args.out}")


if __name__ == "__main__":
    main()
