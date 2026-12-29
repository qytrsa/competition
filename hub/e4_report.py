"""Assemble one zero-shot E4 handoff. Never write into a training run."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics

from report_bottleneck import summarize

ROOT = Path(__file__).resolve().parents[1]
KEYS = ("siglip_b16", "mobileclip2_s2", "mobileclip2_s0")
SIDES = ("query", "gallery")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, content):
    if not isinstance(content, str):
        content = json.dumps(content, ensure_ascii=False, indent=2)
    path.write_text(content.rstrip() + "\n", encoding="utf8")


def profile(path):
    raw = read(path)
    times = raw["execution_summary"]["all_inference_times"]
    layers = raw["execution_detail"]
    if not times or not layers or any(type(t) is not int or t <= 0 for t in times):
        raise ValueError(f"Incomplete measurement: {path}")
    if any(not row.get("compute_unit") or not row.get("type") or
           row["execution_time"] < 0 for row in layers):
        raise ValueError("Unattributed operator or invalid time")
    summary = summarize(path, top=8)
    counts = Counter(x["compute_unit"] for x in layers)
    fallbacks = Counter((x["compute_unit"], x["type"]) for x in layers
                        if x["compute_unit"] != "NPU")
    return dict(profile_sha256=sha(path), samples_us=times,
                measured_us=summary["measured_inference_us"],
                estimated_us=summary["estimated_inference_us"],
                layer_count=len(layers), unit_counts=dict(counts),
                non_npu=[dict(unit=u, op=op, count=n) for (u,op),n in sorted(fallbacks.items())],
                layer_sum_us=summary["layer_sum_us"], by_type=summary["by_type"],
                slowest_layers=[dict(index=i, op=x["type"], unit=x["compute_unit"],
                                     us=x["execution_time"]) for i,x in sorted(
                    enumerate(layers), key=lambda pair: -pair[1]["execution_time"])[:8]])


def collect(run):
    root = run/"exports"
    local = read(run/"eval_onnx.json")
    if local["label_mode"] != "swap_aware" or local["index_sha256"] != sha(
            ROOT/"data"/"splits"/"scenes_val_index.json"):
        raise ValueError("Validation index mismatch")
    cfg, profiles, events = {}, {}, []
    for side in SIDES:
        c = read(root/f"{side}_config.json")
        jobs = read(root/f"{side}_jobs.json")
        if (jobs["run_id"] != run.name or c["run_id"] != run.name
                or jobs["side"] != side or c["side"] != side
                or c["alpha"] != local["alpha"]
                or c["onnx_sha256"] != local["onnx_sha256"][side]
                or jobs["onnx_sha256"] != c["onnx_sha256"]
                or sha(root/f"{side}.onnx") != c["onnx_sha256"]
                or not 0 <= c["max_abs_error"] < 1e-4):
            raise ValueError("Model, export and job metadata do not match")
        if not (jobs.get("compile_success") and jobs.get("profile_success")
                and jobs["device"] == "Arduino VENTUNO Q"):
            raise ValueError(f"{run.name}/{side} missing a successful device job")
        if not run.name.startswith("e04_" + c["model_key"] + "_"):
            raise ValueError("Mismatched run")
        cfg[side] = c
        p = profile(root/f"{side}_profile.json")
        p.update({k:jobs[k] for k in ("device", "sdk", "compile_version", "profile_version",
                                       "compile_success", "profile_success", "profile_checked")})
        p["compile_options"] = jobs.get("compile_options", "")
        p["prior_failed_compiles"] = []
        for failed in jobs.get("failed_attempts", []):
            if failed["compile_success"] is not False:
                raise ValueError("Expected a failed compile in the retry history")
            p["prior_failed_compiles"].append({k:failed[k] for k in (
                "compile_options", "compile_version", "compile_checked", "compile_success")})
            events.append(dict(side=side, action="compile", job_id=failed["compile"],
                               checked_utc=failed["compile_checked"], success=False))
        profiles[side] = p
        events.extend(dict(side=side, action=k, job_id=jobs[k],
                           checked_utc=jobs[k+"_checked"], success=jobs[k+"_success"])
                      for k in ("compile", "profile"))
    a,b = cfg.values()
    if any(a[k]!=b[k] for k in ("model_key", "weights_sha256", "embed_dim", "mean", "std",
                                  "external", "internal", "resize", "alpha")):
        raise ValueError("Do not pair different models")
    metrics = {k:local[k] for k in ("recall_at_1", "recall_at_5", "recall_at_10", "map",
                                     "alpha", "index_sha256", "n_query", "n_gallery", "label_mode")}
    fallback = [dict(side=s, **item) for s in SIDES for item in profiles[s]["non_npu"]]
    metrics.update(run_id=run.name, model_key=a["model_key"], embed_dim=a["embed_dim"],
                   accuracy_scope=local["scope"], latency_scope="AI Hub mean of all_inference_times, ms",
                   compile_ok=True, profile_ok=True, fallback_ops=fallback)
    for s in SIDES:
        metrics[f"latency_{s}_ms"] = round(statistics.mean(profiles[s]["samples_us"])/1000, 8)
    metrics["latency_sum_ms"] = round(sum(metrics[f"latency_{s}_ms"] for s in SIDES), 8)
    check = run/"resize_check.json"
    if check.is_file():
        comparison = read(check)
        for k in ("index_sha256", "alpha", "model_key", "weights_sha256"):
            expected = local["index_sha256"] if k == "index_sha256" else a[k]
            if comparison[k] != expected:
                raise ValueError("Resize comparison mismatch")
        metrics["pytorch_resize_check"] = comparison
    return cfg, metrics, profiles, sorted(events, key=lambda e: e["checked_utc"])


def build(key, suffix, stage):
    run = ROOT/"runs"/f"e04_{key}_{suffix}_s0"
    if not suffix.isalnum() or key not in KEYS or not suffix.startswith("pre"):
        raise ValueError("Only pre-screen exports are supported")
    cfg, metrics, profiles, events = collect(run)
    for folder in [run] + ([ROOT/"reports"/"e4_ventuno"/run.name] if stage else []):
        folder.mkdir(exist_ok=True, parents=True)
        write(folder/"metrics.json", metrics)
        write(folder/"profile.json", profiles)
        write(folder/"config.json", cfg)
    write(run/"events.jsonl", "\n".join(json.dumps(e) for e in events))
    write(run/"conclusion.txt", f"{key} 零样本双路均值和 {metrics['latency_sum_ms']:.5f} ms，"
          f"非 NPU 记录 {sum(x['count'] for x in metrics['fallback_ops'])} 条。"
          f"本地 ONNX 合成集 mAP {metrics['map']:.4f}。")
    print(run.name, metrics["latency_sum_ms"], metrics["fallback_ops"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", choices=KEYS, default=KEYS)
    parser.add_argument("--suffix", default="pre224")
    parser.add_argument("--stage-report", action="store_true",
                        help="Write local copies without job IDs in reports/e4_ventuno")
    args = parser.parse_args()
    for key in args.models:
        build(key, args.suffix, args.stage_report)
