"""Compile verified zero-shot exports and fetch profiles. No sharing/submission."""
import argparse
import hashlib
import json
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import qai_hub as hub
from report_bottleneck import summarize

ROOT = Path(__file__).resolve().parents[1]
KEYS = ["mobileclip2_s0", "mobileclip2_s2", "siglip_b16"]


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def run(key, side, suffix, submit):
    root = ROOT / "runs" / f"e04_{key}_{suffix}_s0" / "exports"
    cfg = json.loads((root / (side + "_config.json")).read_text(encoding="utf8"))
    onnx = root / (side + ".onnx")
    with onnx.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if (cfg["onnx_sha256"] != digest or not 0 <= cfg["max_abs_error"] < 1e-4
            or cfg["model_key"] != key or cfg["side"] != side):
        raise ValueError("Unexpected export")
    state = root / (side + "_jobs.json")
    info = json.loads(state.read_text()) if state.exists() else {
        "onnx_sha256": digest, "sdk": str(hub.__version__), "created": now(),
        "device": "Arduino VENTUNO Q", "run_id": root.parent.name, "side": side}
    if info["onnx_sha256"] != digest:
        raise ValueError("Separate run required")
    if not submit:
        print(root.parent.name, side, digest, "local manifest verified")
        return True

    def save():
        tmp = state.with_suffix(".tmp")
        tmp.write_text(json.dumps(info, indent=2), encoding="utf8")
        tmp.replace(state)

    def launch(kind, fn):
        if kind in info:
            job = hub.get_job(info[kind])
        else:
            job = fn()
            info[kind] = job.job_id
            save()
        print(key, side, kind, job.job_id, flush=True)
        deadline = time.monotonic() + 1800
        previous = None
        while True:
            status = job.get_status()
            if status.code != previous:
                print(key, side, kind, status.code, now(), flush=True)
                previous = status.code
            if status.finished:
                break
            if time.monotonic() > deadline:
                raise TimeoutError("Resume with the same arguments")
            time.sleep(8)
        info[kind + "_success"] = bool(status.success)
        info[kind + "_status"] = str(status.code)
        info[kind + "_checked"] = now()
        info[kind + "_version"] = str(job.hub_version)
        save()
        if not status.success:
            raise RuntimeError("AI Hub job failed")
        return job

    device = hub.Device(info["device"])
    label = root.parent.name + "_" + side
    if "compile" not in info and "source" not in info:
        print(label, "upload", onnx.stat().st_size, now(), flush=True)
        source = hub.upload_model(str(onnx), name=label)
        info["source"] = source.model_id
        save()
        print(label, "upload complete", now(), flush=True)
    compile_job = launch("compile", lambda: hub.submit_compile_job(
        model=hub.get_model(info["source"]), device=device, name=label))
    profile = launch("profile", lambda: hub.submit_inference_job(
        model=compile_job.get_target_model(), device=device, name=label + "_profile",
        inputs=None, profile=True))
    target = root / (side + "_profile.json")
    if not target.exists():
        profile.download_profile(str(target))
    s = summarize(target, top=8)
    if not s["layer_count"] or not s["measured_inference_us"]:
        raise ValueError("Missing profile details")
    s["file"] = target.name
    (root / (side + "_summary.json")).write_text(json.dumps(s, indent=2), encoding="utf8")
    print(key, side, s["measured_inference_us"], s["by_unit"], flush=True)
    return True


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--submit", action="store_true", help="upload to AI Hub and profile")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--models", nargs="+", choices=KEYS, default=KEYS)
    p.add_argument("--side", choices=["query", "gallery"], required=True)
    p.add_argument("--suffix", default="pre224")
    args = p.parse_args()
    if args.verbose:
        hub.set_verbose(True)
    if not args.suffix.isalnum():
        p.error("Use an alphanumeric variant")
    failed = []
    with ThreadPoolExecutor(3) as ex:
        jobs = {k: ex.submit(run, k, args.side, args.suffix, args.submit) for k in dict.fromkeys(args.models)}
        for k, job in jobs.items():
            try:
                job.result()
            except Exception as e:
                import traceback
                print(k, type(e).__name__, [(Path(s.filename).name, s.lineno)
                                              for s in traceback.extract_tb(e.__traceback__)[-5:]])
                failed.append(k)
    if failed:
        raise SystemExit(f"Check local exports or AI Hub status for {failed}")
