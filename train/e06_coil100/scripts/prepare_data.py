"""Reconstruct historical R1 paths/labels. No downloads and no writes by default."""
import argparse
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def views(objects, angles):
    return [{"path": f"data/coil100/obj{i}__{a}.png", "instance": i, "angle": a}
            for i in sorted(objects) for a in angles]


def build():
    ids = list(range(1, 101))
    random.Random(0).shuffle(ids)
    train = views(ids[:60], range(0, 360, 5))
    paths = {r["path"] for r in train}
    result = {"train": {"records": train}}
    for split, targets in (("val", ids[60:80]), ("test", ids[80:])):
        queries = views(targets, (20, 80, 160, 200, 280))
        gallery = views(targets, (0, 120, 240))
        # Historical R1 intentionally reproduced here, including overlap.
        for item in views(ids[:60], (45, 165, 285)):
            gallery.append(dict(item, role="distractor"))
        positives = [[j for j, g in enumerate(gallery) if g["instance"] == q["instance"]]
                     for q in queries]
        overlap = paths.intersection(r["path"] for r in gallery)
        if len(overlap) != 180 or any(len(p) != 3 for p in positives):
            raise ValueError("Unexpected R1 gallery or ground truth")
        print(f"{split}: 100 queries, 240 gallery images, {len(overlap)} shared with training")
        result[split] = dict(queries=queries, gallery=gallery, q2pos=positives)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true", help="Verify PNG files and create local indices")
    args = parser.parse_args()
    splits = build()
    if not args.write:
        return
    for row in views(range(1, 101), range(0, 360, 5)):
        if not (ROOT / row["path"]).is_file():
            raise FileNotFoundError(row["path"])
    dest = ROOT / "data" / "splits"
    dest.mkdir(parents=True, exist_ok=False)
    for key, val in splits.items():
        (dest / f"{key}_index.json").write_text(json.dumps(val, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
