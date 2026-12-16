# -*- coding: utf-8 -*-
"""
E7 路径三（升级版）：SOP 商品合成进 COCO 真实场景

替代自采拍摄。对每个 (实例, 场景) 组合生成一组三元样本：
  positive    物体贴入真实场景（随机位置/尺度/旋转/亮度，物体可小至 0.5% 面积）
  neg_empty   同一场景同一构图的"挖空"难负（= 原背景图，物体缺席）
  neg_swap    同一场景同一位置贴入同大类另一实例（"同款替换"难负）
  query       物体 bbox 外扩 1.4 倍后的方形特写裁剪（模拟官方 query 形态）

优势：贴图位置与尺度已知，掩码精确，无需分割模型；负样本与正样本
逐像素同场景，是官方测试集难负结构的严格复刻。

产物：
  data/splits/synth_scenes/           合成图像（512x512，生成数据允许落盘）
  data/splits/scenes_val_index.json   合成验证集索引（query/pos/neg_empty/neg_swap）

用法：
  python data/synth_scenes.py --n-scenes-per-instance 3 --n-instances-per-super 6 --seed 0
"""
import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

SPLIT_DIR = Path(__file__).resolve().parent / "splits"
SOP_ROOT = Path(__file__).resolve().parent / "raw" / "Stanford_Online_Products"
COCO_ROOT = Path(__file__).resolve().parent / "raw" / "val2017"
OUT_DIR = SPLIT_DIR / "synth_scenes"

SIZE = 512
FEATHER = 3          # 掩码边缘羽化像素
ANGLE_MAX = 10       # 随机旋转上限（度）
AREA_MIN, AREA_MAX = 0.005, 0.25   # 物体占画面面积比例范围（官方下限 0.5%）
BRIGHT_RANGE = (0.75, 1.25)        # 物体亮度扰动


def extract_foreground(img: Image.Image, thresh: int = 235):
    """白底商品图 -> (前景 RGBA, 有效面积占比)。返回 None 表示抠图不可靠。"""
    gray = np.asarray(img.convert("L"))
    mask = (gray < thresh).astype(np.uint8)

    # 只保留最大连通域（BFS，降采样加速），去掉边缘噪点
    ys, xs = np.where(mask)
    if len(ys) < 200:
        return None
    H, W = mask.shape
    lab = np.zeros_like(mask, dtype=np.int32)
    cur = 0
    best, best_n = 0, 0
    step = 4  # 粗采样加速：隔 4 像素找种子
    from collections import deque
    for y in range(0, H, step):
        for x in range(0, W, step):
            if mask[y, x] and lab[y, x] == 0:
                cur += 1
                q = deque([(y, x)])
                lab[y, x] = cur
                n = 0
                while q:
                    cy, cx = q.popleft()
                    n += 1
                    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        ny, nx = cy + dy, cx + dx
                        if 0 <= ny < H and 0 <= nx < W and mask[ny, nx] and lab[ny, nx] == 0:
                            lab[ny, nx] = cur
                            q.append((ny, nx))
                if n > best_n:
                    best, best_n = cur, n
    if best == 0:
        return None
    mask = (lab == best).astype(np.uint8)

    ratio = float(mask.mean())
    if ratio < 0.01 or ratio > 0.95:
        return None

    ys, xs = np.where(mask)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    obj = np.asarray(img.convert("RGB"))[y0:y1 + 1, x0:x1 + 1]
    m = mask[y0:y1 + 1, x0:x1 + 1]

    # 腐蚀掩码去白边残留，再羽化边缘
    m_img = Image.fromarray((m * 255).astype(np.uint8)).filter(
        ImageFilter.MinFilter(5)
    ).filter(ImageFilter.GaussianBlur(FEATHER))
    m = (np.asarray(m_img) > 127).astype(np.uint8)
    if m.sum() < 100:
        return None
    ys, xs = np.where(m)
    obj = obj[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    m = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    m_img = Image.fromarray((m * 255).astype(np.uint8))
    rgba = np.dstack([obj, np.asarray(m_img)])
    return Image.fromarray(rgba, "RGBA"), ratio


def load_pools(n_inst_per_super, supers, seed):
    """从 SOP 测试划分挑选前景实例（实例不进训练），按大类分组。"""
    import csv
    rng = random.Random(seed)
    by_super = defaultdict(lambda: defaultdict(list))
    with open(SOP_ROOT / "Ebay_test.txt", encoding="utf-8") as f:
        f.readline()
        for line in f:
            p = line.split()
            if len(p) == 4:
                by_super[int(p[2])][int(p[1])].append(p[3])
    pools = {}
    for sid in sorted(by_super):
        if supers and sid not in supers:
            continue
        insts = sorted(by_super[sid])
        if len(insts) < n_inst_per_super:
            continue
        sel = rng.sample(insts, n_inst_per_super)
        pools[sid] = {cid: by_super[sid][cid] for cid in sel}
    return pools


def composite(bg: Image.Image, obj: Image.Image, rng, obj_area_frac):
    """把前景按目标面积占比贴入背景，返回 (贴图结果, 物体 bbox)。"""
    bg = bg.convert("RGB")
    W, H = bg.size
    ow, oh = obj.size
    # 目标：物体面积 = obj_area_frac * 画面面积；比例接近原比例
    scale = math.sqrt(obj_area_frac * W * H / max(ow * oh, 1))
    scale = min(scale, min(W, H) * 0.9 / max(ow, oh))
    nw, nh = max(8, int(ow * scale)), max(8, int(oh * scale))
    o = obj.resize((nw, nh), Image.LANCZOS)

    ang = rng.uniform(-ANGLE_MAX, ANGLE_MAX)
    o = o.rotate(ang, expand=True, resample=Image.BICUBIC)

    # 亮度扰动（只作用前景 RGB）
    b = rng.uniform(*BRIGHT_RANGE)
    arr = np.asarray(o).astype(np.float32)
    arr[..., :3] = np.clip(arr[..., :3] * b, 0, 255)
    o = Image.fromarray(arr.astype(np.uint8), "RGBA")

    x = rng.randint(0, W - o.size[0])
    y = rng.randint(0, H - o.size[1])
    bg.paste(o, (x, y), o)
    return bg, (x, y, x + o.size[0], y + o.size[1])


def make_query(img: Image.Image, bbox, pad: float = 1.4):
    """物体 bbox 外扩后取方形裁剪，resize 512（模拟官方 query 特写）。"""
    W, H = img.size
    x0, y0, x1, y1 = bbox
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    side = max(x1 - x0, y1 - y0) * pad
    side = min(side, min(W, H))
    half = side / 2
    x0 = max(0, int(cx - half)); y0 = max(0, int(cy - half))
    x1 = min(W, int(cx + half)); y1 = min(H, int(cy + half))
    q = img.crop((x0, y0, x1, y1))
    s = min(q.size)
    q = q.crop((0, 0, s, s)) if q.size[0] >= q.size[1] else q.crop((0, 0, q.size[0], q.size[1]))
    return q.resize((SIZE, SIZE), Image.LANCZOS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-scenes-per-instance", type=int, default=3)
    ap.add_argument("--n-instances-per-super", type=int, default=6)
    ap.add_argument("--supers", type=int, nargs="*", default=None,
                    help="限定大类 id；缺省用全部可用大类")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--thresh", type=int, default=235)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    if not COCO_ROOT.exists():
        raise SystemExit(f"未找到背景图目录 {COCO_ROOT}，请先解压 val2017")

    bgs = sorted(COCO_ROOT.glob("*.jpg"))
    if not bgs:
        raise SystemExit(f"{COCO_ROOT} 中没有图片")
    rng.shuffle(bgs)

    pools = load_pools(args.n_instances_per_super, set(args.supers) if args.supers else None, args.seed)
    supers = sorted(pools)
    print(f"[info] 可用大类 {len(supers)} 个，背景图 {len(bgs)} 张")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fg_cache = {}
    records, skipped = [], {"fg": 0, "io": 0}
    bg_i = 0

    for sid in supers:
        inst_map = pools[sid]
        # 预提取该大类所有实例的前景
        for cid in inst_map:
            src = SOP_ROOT / inst_map[cid][0]
            img = Image.open(src)
            fg = extract_foreground(img, thresh=args.thresh)
            fg_cache[cid] = fg
        for cid in inst_map:
            fg = fg_cache.get(cid)
            if fg is None:
                skipped["fg"] += 1
                continue
            obj, _ = fg
            for k in range(args.n_scenes_per_instance):
                if bg_i >= len(bgs):
                    break
                bg_path = bgs[bg_i]; bg_i += 1
                bg = Image.open(bg_path)
                # 保证贴图分辨率不小于 512
                if min(bg.size) < SIZE:
                    bg = bg.resize(
                        (max(SIZE, bg.size[0]), max(SIZE, bg.size[1])), Image.LANCZOS
                    )
                area = rng.uniform(AREA_MIN, AREA_MAX)
                try:
                    pos, bbox = composite(bg.copy(), obj, rng, area)
                    swap_candidates = [c for c in inst_map
                                       if c != cid and fg_cache.get(c) is not None]
                    if not swap_candidates:
                        skipped["fg"] += 1
                        continue
                    swap_class_id = rng.choice(swap_candidates)  # 同大类另一实例
                    swap_obj = fg_cache[swap_class_id]
                    neg_swap, _ = composite(bg.copy(), swap_obj[0], rng, area)
                except ValueError:
                    skipped["io"] += 1
                    continue

                stem = f"sup{sid:02d}_c{cid:05d}_s{bg_path.stem}"
                pos.save(OUT_DIR / f"{stem}_pos.jpg", quality=90)
                neg_empty = bg.resize((SIZE, SIZE), Image.LANCZOS) if bg.size != (SIZE, SIZE) else bg.copy()
                neg_empty.save(OUT_DIR / f"{stem}_empty.jpg", quality=90)
                neg_swap.save(OUT_DIR / f"{stem}_swap.jpg", quality=90)
                q = make_query(pos, bbox)
                q.save(OUT_DIR / f"{stem}_query.jpg", quality=90)

                records.append({
                    "id": stem,
                    "super_class_id": sid,
                    "query_class_id": cid,
                    "swap_class_id": swap_class_id,
                    "query": f"splits/synth_scenes/{stem}_query.jpg",
                    "positive": f"splits/synth_scenes/{stem}_pos.jpg",
                    "hard_neg_empty_scene": f"splits/synth_scenes/{stem}_empty.jpg",
                    "hard_neg_same_class_swap": f"splits/synth_scenes/{stem}_swap.jpg",
                    "object_area_frac": round(area, 4),
                    "source_bg": f"raw/val2017/{bg_path.name}",
                })
            if bg_i >= len(bgs):
                break

    meta = {
        "note": "合成场景验证集：neg_empty=同场景挖空（原背景），neg_swap=同款替换；"
                "query 为贴图 bbox 外扩 1.4 倍方形裁剪",
        "seed": args.seed, "n_records": len(records),
        "skipped_fg": skipped["fg"], "skipped_io": skipped["io"],
    }
    out = SPLIT_DIR / "scenes_val_index.json"
    out.write_text(json.dumps({"meta": meta, "records": records},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] 三元组 {len(records)} 组（query/pos/empty/swap 各一张）-> {out}")
    print(f"[info] 前景不可靠跳过 {skipped['fg']} 个实例，IO 异常 {skipped['io']} 次")


if __name__ == "__main__":
    main()
