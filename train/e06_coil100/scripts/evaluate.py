# -*- coding: utf-8 -*-
"""权重重载复现验证 + 测试集评测 + 本地推理时延（T4 第 11 条 / T5）。

用法
  python scripts/evaluate.py --run r1_e06_clipb32_expb_s0                # 复现 val
  python scripts/evaluate.py --run r1_e06_clipb32_expc_s0 --split test   # 方案确定后再跑
  python scripts/evaluate.py --run r1_e06_clipb32_expc_s0 --split test --save-emb
"""
import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ["USE_HUB_KERNELS"] = "NO"
sys.path.insert(0, str(LAB / "scripts"))

import numpy as np                                                        # noqa: E402
import torch                                                             # noqa: E402

from clip_common import (EvalImageDataset, apply_freeze_policy, build_model,  # noqa: E402
                         embed_items, load_index)
from metrics import retrieval_metrics                                    # noqa: E402


def load_run_model(run_dir, device):
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    experiment = cfg["exp"]
    k = cfg["config"]
    model = build_model(k["model_id"]).to(device)
    expected = set(apply_freeze_policy(model, experiment))
    ckpt = run_dir.parents[1] / "checkpoints" / run_dir.name / "best_trainable.pt"
    if expected:
        blob = torch.load(ckpt, map_location=device, weights_only=True)
        if blob["exp"] != experiment or set(blob["state"]) != expected:
            raise ValueError("Checkpoint does not match the configured training policy")
        model.load_state_dict(blob["state"], strict=False)
        print(f"Loaded {ckpt.name}, epoch {blob['epoch']}")
    else:
        blob = None
    model.eval()
    return model, cfg, blob


@torch.no_grad()
def measure_latency(model, size, device, n=100, warmup=20):
    ds = EvalImageDataset([{"path": f"data/coil100/obj1__{a}.png"} for a in (0, 5, 10)], size)
    x = ds[0][None].to(device)
    for _ in range(warmup):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            model(x)
    torch.cuda.synchronize()
    times = []
    for _ in range(n):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            model(x)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    return {"n": n, "median_ms": round(statistics.median(times), 3),
            "p90_ms": round(sorted(times)[int(0.9 * n) - 1], 3),
            "mean_ms": round(float(np.mean(times)), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--save-emb", action="store_true")
    args = ap.parse_args()
    if args.run is not None and (not args.run or args.run in (".", "..") or Path(args.run).name != args.run):
        ap.error("Expected a single run directory name")
    if not args.device.startswith("cuda") or not torch.cuda.is_available():
        ap.error("R1 requires a CUDA GPU")

    run_dir = LAB / "runs" / args.run
    if not run_dir.exists():
        raise SystemExit(f"找不到 run 目录 {run_dir}")
    device = args.device
    model, cfg, meta = load_run_model(run_dir, device)
    size = cfg["config"].get("image_size", 224)

    index = load_index(f"data/splits/{args.split}_index.json")
    gallery = embed_items(model, index["gallery"], size, device=device)
    queries = embed_items(model, index["queries"], size, device=device)
    m = retrieval_metrics(queries, gallery, index["q2pos"])
    print(f"[{args.split}] R@1={m['recall_at_1']:.4f} R@5={m['recall_at_5']:.4f} "
          f"R@10={m['recall_at_10']:.4f} mAP={m['map']:.4f}")

    out = {"run": args.run, "split": args.split, "metrics": m,
           "latency": measure_latency(model, size, device)}

    if args.split == "val":
        ref = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
        same = all(abs(ref["metrics"][k] - m[k]) < 1e-9 for k in m)
        out["reproduced_exactly"] = same
        out["reference_metrics"] = ref["metrics"]
        print(f"    与训练记录一致：{same}")

    if args.save_emb:
        np.save(run_dir / f"emb_{args.split}_q.npy", queries)
        np.save(run_dir / f"emb_{args.split}_g.npy", gallery)

    p = run_dir / f"eval_{args.split}.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"    本地 GPU 单图时延（batch=1，{out['latency']['n']} 次中位）"
          f"{out['latency']['median_ms']} ms  → 写出 {p}")
    return 0 if out.get("reproduced_exactly", True) else 1


if __name__ == "__main__":
    sys.exit(main())
