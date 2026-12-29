# -*- coding: utf-8 -*-
"""加载 E4 训练得到的可训练权重，在 swap-aware 合成场景集上复评。

用法（仓库 root 或本目录均可；无 GPU 时可加 --device cpu）：
  python scripts/evaluate.py --run e04_siglip_b16_lastblock_s0
  python scripts/evaluate.py --run e04_mobileclip2_s0_lastblock_s0 --which last --device cpu

写出 runs/<run>/eval_<best|last>.json，并与训练时 metrics.json 核对数值一致性。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
REPO = LAB.parents[1]
sys.path.insert(0, str(LAB / "scripts"))

import torch                                                            # noqa: E402

from towers import (ALPHA_GRID, apply_freeze_policy, build_model,        # noqa: E402
                    load_trainable_checkpoint, spec_to_jsonable)
from scene_eval import evaluate_scenes                                  # noqa: E402

METRIC_KEYS = ("recall_at_1", "recall_at_5", "recall_at_10", "map")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="训练 run 目录名（runs/<run>）")
    ap.add_argument("--which", choices=["best", "last"], default="best")
    ap.add_argument("--device", default=None, help="默认 cuda（可用则）否则 cpu")
    ap.add_argument("--batch-size", type=int, default=None)
    args = ap.parse_args()
    if not args.run or args.run in (".", "..") or Path(args.run).name != args.run:
        ap.error("Expected a single run directory name")

    run_dir = LAB / "runs" / args.run
    if not (run_dir / "config.json").is_file():
        raise SystemExit(f"找不到训练 run 配置：{run_dir / 'config.json'}")
    cfg_doc = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    cfg = cfg_doc["config"]
    key = cfg_doc["model_key"]
    policy = cfg_doc["freeze_policy"]
    size = int(cfg.get("internal_size", 224))
    alpha_grid = [float(a) for a in cfg.get("alpha_grid", ALPHA_GRID)]
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = LAB / "checkpoints" / args.run / f"{args.which}_trainable.pt"
    if not ckpt.is_file():
        raise SystemExit(f"找不到 checkpoint：{ckpt}")

    model, spec = build_model(key, device="cpu")
    apply_freeze_policy(model, policy)
    blob = load_trainable_checkpoint(model, ckpt, device="cpu")
    if blob.get("model_key") not in (None, key) or blob.get("freeze_policy") not in (None, policy):
        raise SystemExit("checkpoint 元信息与 run 配置不一致")
    model.to(device).eval()

    n_params = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"== E4 复评 | run {args.run} | {key} ({policy}) | which={args.which} epoch={blob.get('epoch')} | "
          f"设备 {device} | 可训练参数 {n_train:,}/{n_params:,}")

    batch_size = args.batch_size or int(cfg.get("eval_batch_size", 64))
    result = evaluate_scenes(
        model, spec, index_path=cfg["data"]["scene_index"], device=device,
        size=size, alpha_grid=alpha_grid, batch_size=batch_size, num_workers=0)
    b = result["best"]
    flat = {k: b[k] for k in METRIC_KEYS}
    out = {
        "run": args.run,
        "which": args.which,
        "checkpoint": str(ckpt.relative_to(REPO)),
        "epoch": blob.get("epoch"),
        "model_key": key,
        "model_name": spec["model_name"],
        "pretrained": spec["pretrained"],
        "freeze_policy": policy,
        "device": device,
        "spec": spec_to_jsonable(spec),
        "alpha": b["alpha"],
        **flat,
        **result,
    }

    # 与训练记录核对
    ref_path = run_dir / "metrics.json"
    if ref_path.is_file():
        ref = json.loads(ref_path.read_text(encoding="utf-8"))
        if args.which == "best" and ref.get("best_epoch") == blob.get("epoch"):
            ref_m = {k: ref[k] for k in METRIC_KEYS}
        elif args.which == "last" and ref.get("final_epoch") == blob.get("epoch"):
            ref_m = {k: ref["final"][k] for k in METRIC_KEYS}
        else:
            ref_m = None
        if ref_m is not None:
            diff = max(abs(float(ref_m[k]) - float(flat[k])) for k in METRIC_KEYS)
            out["matches_training_metrics"] = bool(diff <= 2e-4)
            out["max_abs_diff_vs_training"] = float(diff)
            out["reference_metrics"] = ref_m
            print(f"   与训练记录最大差异 {diff:.2e} -> 一致：{out['matches_training_metrics']}")

    out_path = run_dir / f"eval_{args.which}.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"   scene mAP={flat['map']:.4f} @α={b['alpha']:.1f} R@1={flat['recall_at_1']:.4f} "
          f"R@10={flat['recall_at_10']:.4f} -> {out_path}")
    return 0 if out.get("matches_training_metrics", True) else 1


if __name__ == "__main__":
    sys.exit(main())