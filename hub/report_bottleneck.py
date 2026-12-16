# -*- coding: utf-8 -*-
"""
hub/report_bottleneck.py — 剖析报告 → 瓶颈表

输入：qai_hub 下载的原始 profile JSON（submit_profile_job / submit_inference_job）
输出：终端表格 + 与输入同名的 <stem>_bottleneck.json

用法：
  python hub/report_bottleneck.py runs/e00_smoke_dual_s0/exports/query_profile.json
  python hub/report_bottleneck.py runs/e00_smoke_dual_s0/exports/*_profile.json --top 8

口径说明：
  原始单位是微秒（us），本脚本不换算，只在打印时附带 ms。
  estimated_inference_time 是官方估算的单次推理时延；
  逐层 execution_time 之和可以大于或小于它，两者存在差额。
  该差额只能确认"未被逐层明细解释"，不能据此断定其成因为数据搬运、调度或
  上下文切换，故一律记为"未归因时延差额"，不得当作已知开销使用。

  2026-12-16 补充（E1 CLIP-512 实证）：差额可正可负。
  E0 微图：逐层之和 243 us < 估算 495 us；
  CLIP-512 query：逐层之和 43722 us > 估算 18379 us。
  且两例中 estimated_inference_time 都等于 all_inference_times 的最小值。
  因此逐层耗时不具备可加性，绝对时延一律以实测 all_inference_times 为准，
  逐层表只用于算子之间的相对比较。
"""
import argparse
import statistics
import glob
import json
from pathlib import Path


def summarize(path: Path, top: int) -> dict:
    d = json.loads(path.read_text(encoding="utf-8"))
    summary = d.get("execution_summary", {})
    layers = d.get("execution_detail", [])
    est = summary.get("estimated_inference_time")

    by_unit, by_type = {}, {}
    for layer in layers:
        t, u = int(layer["execution_time"]), layer["compute_unit"]
        by_unit[u] = by_unit.get(u, 0) + t
        cur = by_type.setdefault(layer["type"], {"us": 0, "count": 0})
        cur["us"] += t
        cur["count"] += 1

    layer_sum = sum(by_unit.values())
    denom = layer_sum or 1
    unattributed = (est - layer_sum) if isinstance(est, int) else None

    times = summary.get("all_inference_times") or []
    measured = None
    if times:
        arr = sorted(int(t) for t in times)
        measured = {"n": len(arr), "min": arr[0],
                    "median": statistics.median(arr),
                    "p90": statistics.quantiles(arr, n=10, method="inclusive")[8] if len(arr)>1 else arr[0], "max": arr[-1],
                    "mean": sum(arr) / len(arr)}
    ratio = (layer_sum / measured["median"]) if measured and measured["median"] else None

    ranked = sorted(layers, key=lambda x: -int(x["execution_time"]))[:top]
    return {
        "file": str(path),
        "estimated_inference_us": est,
        "measured_inference_us": measured,
        "layer_count": len(layers),
        "layer_sum_us": layer_sum,
        "layer_sum_over_measured_median": ratio,
        "unattributed_gap_us": unattributed,
        "unattributed_gap_ratio": (unattributed / est) if (unattributed is not None and est) else None,
        "unattributed_gap_note": "仅表示估算与逐层之和的差额，可正可负，成因未经验证；"
                                "绝对时延以 measured_inference_us 为准",
        "by_unit": {k: {"us": v, "share": v / denom} for k, v in
                    sorted(by_unit.items(), key=lambda kv: -kv[1])},
        "by_type": {k: {"us": v["us"], "count": v["count"], "share": v["us"] / denom} for k, v in
                    sorted(by_type.items(), key=lambda kv: -kv[1]["us"])},
        "top_layers": [{"name": x["name"], "type": x["type"], "unit": x["compute_unit"],
                        "us": int(x["execution_time"]),
                        "share": int(x["execution_time"]) / denom} for x in ranked],
    }


def report(path: Path, top: int, write: bool) -> dict:
    s = summarize(path, top)
    est = s["estimated_inference_us"]
    print(f"\n=== {path.name} ===")
    print(f"层数 {s['layer_count']} | 官方估算 {est} us ({est/1000:.3f} ms) | "
          f"逐层之和 {s['layer_sum_us']} us ({s['layer_sum_us']/1000:.3f} ms)")
    m = s["measured_inference_us"]
    if m:
        print(f"实测 {m['n']} 次：均值 {m['mean']:.2f} / P90 {m['p90']:.2f} / 最小 {m['min']} / 中位 {m['median']} / 最大 {m['max']} us"
              f"（中位 {m['median']/1000:.3f} ms）")
    if s["layer_sum_over_measured_median"] is not None:
        print(f"逐层之和 / 实测中位 = {s['layer_sum_over_measured_median']:.2f} "
              f"→ 逐层耗时不可加，绝对时延看实测")
    if s["unattributed_gap_us"] is not None:
        print(f"估算与逐层之和的差额 {s['unattributed_gap_us']} us，占估算 "
              f"{s['unattributed_gap_ratio']*100:.1f}%（可正可负，成因未验证）")

    print("按执行单元：")
    for unit, v in s["by_unit"].items():
        print(f"  {unit:<6} {v['us']:>7} us  逐层占比 {v['share']*100:5.1f}%")

    print("按算子类型：")
    for t, v in s["by_type"].items():
        print(f"  {t:<18} {v['count']:>3} 个  {v['us']:>7} us  占比 {v['share']*100:5.1f}%")

    print(f"最慢 {top} 层：")
    for x in s["top_layers"]:
        print(f"  {x['us']:>7} us  {x['share']*100:5.1f}%  {x['unit']:<5} "
              f"{x['type']:<18} {x['name']}")

    if write:
        out = path.with_name(path.stem + "_bottleneck.json")
        out.write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"写出 {out}")
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("profiles", nargs="+", type=Path)
    ap.add_argument("--top", type=int, default=6)
    ap.add_argument("--no-write", action="store_true", help="只打印，不写 _bottleneck.json")
    args = ap.parse_args()
    paths = [Path(f) for p in args.profiles for f in glob.glob(str(p))
             if not f.endswith("_bottleneck.json")]
    if not paths:
        ap.error("no matching profiles")
    for p in paths:
        report(p, args.top, not args.no_write)


if __name__ == "__main__":
    main()
