# -*- coding: utf-8 -*-
"""
E7 自动划分脚本：Stanford Online Products -> 训练索引 + Track1 同构验证集

SOP 数据说明：
  - class_id       = 单个商品实例（"同一件"）
  - super_class_id = 12 个大类（自行车、相机、笔记本电脑、手机、打印机、显示器、
                      键盘、灯、橱柜、鞋、椅子、水杯），对应"同款替换"的粒度
  - 官方 Ebay_train.txt / Ebay_test.txt 已按实例划分训练/测试，直接沿用

产出（原始图像不入库，只留索引）：
  data/splits/train_index.csv   训练集索引（官方划分，含实例级分组信息）
  data/splits/val_index.json    同构验证集索引：
      query       每个实例 1 张，中心方形裁剪参数（对齐官方 query 形态）
      positives   同实例其余图像
      hard_neg    同款替换：同 super_class_id 不同实例
      distractors 其他大类随机干扰图
      q2pos       直接对接 eval/recall.py 的 recall_at_k(q_emb, g_emb, q2pos)

用法：
  python data/split_sop.py --sop-root data/raw/Stanford_Online_Products \
      --n-super 8 --instances-per-super 4 --hard-neg 5 --distractors 10 --seed 0
"""
import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

DEFAULT_SOP_ROOT = Path(__file__).resolve().parent / "raw" / "Stanford_Online_Products"
SPLIT_DIR = Path(__file__).resolve().parent / "splits"


def load_rows(path: Path):
    """SOP 划分文件为空格分隔的 txt，列序 image_id class_id super_class_id path。"""
    rows = []
    with open(path, encoding="utf-8") as f:
        header = f.readline().split()
        assert header[:4] == ["image_id", "class_id", "super_class_id", "path"], header
        for line in f:
            parts = line.split()
            if len(parts) != 4:
                continue
            image_id, class_id, super_class_id, p = parts
            rows.append(
                {
                    "image_id": int(image_id),
                    "class_id": int(class_id),
                    "super_class_id": int(super_class_id),
                    "path": p,
                }
            )
    return rows


def build_train_index(train_rows):
    """训练索引：官方划分直接沿用，按实例（class_id）分组，供实例级对比学习采样。"""
    by_class = defaultdict(list)
    for r in train_rows:
        by_class[r["class_id"]].append(r["path"])
    out = SPLIT_DIR / "train_index.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["class_id", "image_path"])
        for cid in sorted(by_class):
            for p in by_class[cid]:
                w.writerow([cid, p])
    return len(by_class), len(train_rows)


def build_val_index(test_rows, n_super, inst_per_super, hard_neg, n_distractors, seed):
    """
    Track1 同构验证集：
      - 取自官方测试划分（实例从未参与训练，对齐"测试集是新采集的"这一设定）
      - query = 实例第一张图，中心方形裁剪（官方 query 为方形特写；SOP 图接近白底居中，
        中心方形可近似特写，若后续自采数据需要真 bbox，再由标注文件覆盖）
      - 难负 = 同款替换（同 super_class_id、不同实例）；"同场景挖空"类难负由
        合成脚本 data/synth_negatives.py 单独生成后并入 gallery
      - 干扰图 = 其他大类随机抽样，从 gallery 层面增加检索难度
    """
    rng = random.Random(seed)

    # super_class -> {class_id: [paths]}
    by_super = defaultdict(lambda: defaultdict(list))
    for r in test_rows:
        by_super[r["super_class_id"]][r["class_id"]].append(r["path"])

    supers = sorted(by_super)
    chosen = supers[:n_super] if n_super > 0 else supers

    val, queries = [], []
    gallery_pool = set()
    per_q_items = {}

    for sid in chosen:
        insts = sorted(by_super[sid])
        if len(insts) < inst_per_super:
            raise SystemExit(
                f"super_class {sid} 实例数不足（{len(insts)} < {inst_per_super}），"
                f"请调小 --instances-per-super"
            )
        for cid in rng.sample(insts, inst_per_super):
            paths = sorted(by_super[sid][cid])
            q, poss = paths[0], paths[1:]
            per_q_items[cid] = {"q": q, "pos": poss, "sid": sid}
            gallery_pool.update(poss)

    # 难负（同款替换）与干扰图，逐 query 独立采样
    for cid, item in sorted(per_q_items.items()):
        sid = item["sid"]
        same_super_others = [
            p for c2, it in per_q_items.items()
            if c2 != cid and it["sid"] == sid for p in it["pos"]
        ]
        hard = rng.sample(same_super_others, min(hard_neg, len(same_super_others)))
        others_super = [s for s in chosen if s != sid]
        distractor_src = [p for s in others_super for c2 in by_super[s]
                          for p in by_super[s][c2]]
        distractors = rng.sample(distractor_src, min(n_distractors, len(distractor_src)))

        gallery = item["pos"] + hard + distractors
        for g in gallery:
            gallery_pool.add(g)
        val.append(
            {
                "query_class_id": cid,
                "super_class_id": sid,
                "query": {"path": item["q"], "crop": "center_square", "resize": 512},
                "positives": item["pos"],
                "hard_negatives_same_class_swap": hard,
                "distractors": distractors,
            }
        )
        queries.append(cid)

    idx = {
        "meta": {
            "source": "Stanford_Online_Products Ebay_test.txt",
            "seed": seed,
            "n_superclasses": len(chosen),
            "instances_per_superclass": inst_per_super,
            "n_queries": len(val),
            "n_gallery_unique": len(gallery_pool),
            "note": "query 为中心方形裁剪模拟官方特写；合成难负(挖空)见 synth_negatives.py",
        },
        "queries": val,
    }
    out = SPLIT_DIR / "val_index.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(idx, f, ensure_ascii=False, indent=2)

    # 评测直用格式：q2pos（query 顺序与 val["queries"] 一致，元素为 gallery 索引）
    gallery_list = sorted(gallery_pool)
    gid_of = {g: i for i, g in enumerate(gallery_list)}
    q2pos = [sorted(gid_of[p] for p in v["positives"]) for v in val]
    with open(SPLIT_DIR / "q2pos.json", "w", encoding="utf-8") as f:
        json.dump({"gallery": gallery_list, "q2pos": q2pos}, f)

    return len(val), len(gallery_pool)


def main():
    ap = argparse.ArgumentParser(description="SOP 自动划分：训练索引 + Track1 同构验证集")
    ap.add_argument("--sop-root", type=Path, default=DEFAULT_SOP_ROOT)
    ap.add_argument("--n-super", type=int, default=8, help="参与验证集的大类数量，0=全部12类")
    ap.add_argument("--instances-per-super", type=int, default=4, help="每大类抽取的实例数")
    ap.add_argument("--hard-neg", type=int, default=5, help="每条 query 的同款替换难负数")
    ap.add_argument("--distractors", type=int, default=10, help="每条 query 的干扰图数")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    SPLIT_DIR.mkdir(exist_ok=True)
    train_txt = args.sop_root / "Ebay_train.txt"
    test_txt = args.sop_root / "Ebay_test.txt"
    if not train_txt.exists() or not test_txt.exists():
        raise SystemExit(
            f"未找到 {train_txt} / {test_txt}，请先解压数据集到 {args.sop_root}"
        )

    n_inst, n_img = build_train_index(load_rows(train_txt))
    print(f"[train] 实例数 {n_inst}，图像数 {n_img} -> splits/train_index.csv")

    n_q, n_g = build_val_index(
        load_rows(test_txt), args.n_super, args.instances_per_super,
        args.hard_neg, args.distractors, args.seed,
    )
    print(f"[val]   query 数 {n_q}，gallery 去重后 {n_g} 张 -> splits/val_index.json + q2pos.json")
    print(f"[done]  原始图像未复制，全部为索引引用；随机种子 {args.seed} 可复现")


if __name__ == "__main__":
    main()
