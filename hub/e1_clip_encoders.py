# -*- coding: utf-8 -*-
"""E1 按赛题接口自建零样本基线：openai/clip-vit-base-patch32 双编码器 导出 → 编译 → 剖析

口径来源：https://lpcv.ai/2027LPCVC/tracks/track1/ 第 4.5 节（2026-12-16 核对）
  query_image / gallery_image : RGB → 512×512 → float32 /255 → (1,3,512,512)，无 mean/std
  text_input                  : openai/clip-vit-base-patch32 分词，int32 (1,77)
  融合                        : q = α·v̂ + (1−α)·t̂；重归一化不改变排序，故模型内不归一化
  相似度                      : 余弦，两路输出同为 D=512

用法
  python hub/e1_clip_encoders.py                 # 只导出 ONNX + 本地数值自检
  python hub/e1_clip_encoders.py --run           # 追加编译 + 剖析（会上传模型到 AI Hub）
  python hub/e1_clip_encoders.py --run --alpha 0.3
退出码 0 表示全部通过。
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CACHE = REPO.parent / ".hf_cache"          # 低权限进程写不了用户目录，模型缓存放仓库旁
os.environ.setdefault("HF_HOME", str(CACHE))

import numpy as np                                            # noqa: E402
import torch                                                  # noqa: E402
import torch.nn as nn                                         # noqa: E402
import torch.nn.functional as F                               # noqa: E402
from transformers import CLIPModel, CLIPTokenizer             # noqa: E402

MODEL_ID = "openai/clip-vit-base-patch32"
SIZE = 512
D = 512


class ImageInput(nn.Module):
    def __init__(self, side=None, normalize=False):
        super().__init__()
        self.side = side
        self.normalize = normalize
        self.register_buffer("mean", torch.tensor([0.48145466, 0.4578275, 0.40821073])[None, :, None, None])
        self.register_buffer("std", torch.tensor([0.26862954, 0.26130258, 0.27577711])[None, :, None, None])

    def forward(self, x):
        if self.side:
            x = F.interpolate(x, (self.side, self.side), mode="bilinear", align_corners=False)
        return (x - self.mean) / self.std if self.normalize else x


class GalleryEncoder(nn.Module):
    """gallery 场景图 → 归一化图像嵌入。512≠224，必须开位置编码插值。"""

    def __init__(self, clip, side=None, normalize=False):
        super().__init__()
        self.prepare = ImageInput(side, normalize)
        self.vision = clip.vision_model
        self.proj = clip.visual_projection

    def forward(self, gallery_image):
        out = self.vision(pixel_values=self.prepare(gallery_image), interpolate_pos_encoding=True)
        return F.normalize(self.proj(out[1]), dim=-1)


class QueryEncoder(nn.Module):
    """query 裁剪图 + 类名 → α·v̂ + (1−α)·t̂（多模态 query 编码器）。"""

    def __init__(self, clip, alpha, side=None, normalize=False):
        super().__init__()
        self.prepare = ImageInput(side, normalize)
        self.vision = clip.vision_model
        self.vproj = clip.visual_projection
        self.text = clip.text_model
        self.tproj = clip.text_projection
        self.alpha = float(alpha)

    def forward(self, query_image, text_input):
        v = self.vision(pixel_values=self.prepare(query_image), interpolate_pos_encoding=True)[1]
        v = F.normalize(self.vproj(v), dim=-1)
        t = F.normalize(self.tproj(self.text(input_ids=text_input)[1]), dim=-1)
        return self.alpha * v + (1.0 - self.alpha) * t


def preprocess_image(path):
    """与赛题页 4.5 的示例代码同口径：resize 512 → /255 → HWC→CHW → 加 batch。"""
    from PIL import Image
    img = Image.open(path).convert("RGB").resize((SIZE, SIZE))
    x = np.asarray(img, dtype=np.float32) / 255.0
    return x.transpose(2, 0, 1)[None]


def tokenize(class_name, tokenizer):
    """fixed tokenizer + 补齐/截断 77 + int32；赛题页要求 cls_token 指向 eos。"""
    tok = tokenizer(class_name, padding="max_length", truncation=True,
                    max_length=77, return_tensors="np")
    return tok["input_ids"].astype(np.int32)


def export(model, args, path, input_names, output_names):
    torch.onnx.export(model, args, str(path), input_names=input_names,
                      output_names=output_names, opset_version=17,
                      do_constant_folding=True, dynamo=False,
                      training=torch.onnx.TrainingMode.EVAL)
    return path


def check_onnx(path, feeds):
    import onnxruntime as ort
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    got = sess.run(None, {k: v for k, v in feeds.items()})[0]
    return got


def fallback_ops(profile_path):
    """profile 明细里 compute_unit 非 NPU 的算子，按类型去重。"""
    d = json.loads(Path(profile_path).read_text(encoding="utf-8"))
    bad = {}
    for layer in d.get("execution_detail", []):
        unit = str(layer.get("compute_unit", ""))
        if "NPU" not in unit.upper():
            bad.setdefault(layer["type"], 0)
            bad[layer["type"]] += 1
    return bad


def summarize_profile(profile_path):
    import sys
    sys.path.insert(0, str(REPO / "hub"))
    import report_bottleneck as rb
    return rb.summarize(Path(profile_path), top=5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true", help="上传并提交编译/剖析任务")
    ap.add_argument("--alpha", type=float, default=0.5, help="图文融合权重，默认 0.5")
    ap.add_argument("--size", type=int, default=SIZE, help="输入边长，赛题页为 512")
    ap.add_argument("--name", default=None, help="默认 e01_clip{size}_s0")
    ap.add_argument("--internal-size", type=int, choices=[224, 512])
    ap.add_argument("--clip-normalize", action="store_true")
    args = ap.parse_args()
    if not 0 <= args.alpha <= 1 or args.size not in (224, 512):
        ap.error("invalid alpha or external size")
    if args.name is None:
        args.name = f"e01_clip{args.size}_s0"

    if not args.name or Path(args.name).name != args.name or args.name in (".", ".."):
        ap.error("invalid run name")
    run = REPO / "runs" / args.name
    exp = run / "exports"
    run.mkdir(parents=True, exist_ok=False)
    exp.mkdir()

    print(f"加载 {MODEL_ID}（缓存 {CACHE}），输入 {args.size}×{args.size}")
    clip = CLIPModel.from_pretrained(MODEL_ID).eval()
    tokenizer = CLIPTokenizer.from_pretrained(MODEL_ID)
    tokenizer.add_special_tokens({"cls_token": tokenizer.eos_token})

    qenc = QueryEncoder(clip, args.alpha, args.internal_size, args.clip_normalize).eval()
    genc = GalleryEncoder(clip, args.internal_size, args.clip_normalize).eval()

    rng = np.random.default_rng(0)
    img = rng.random((1, 3, args.size, args.size), dtype=np.float32)
    txt = tokenize("a photo of a mug", tokenizer)

    with torch.no_grad():
        q_ref = qenc(torch.from_numpy(img), torch.from_numpy(txt)).numpy()
        g_ref = genc(torch.from_numpy(img)).numpy()

    q_onnx = exp / "query_encoder.onnx"
    g_onnx = exp / "gallery_encoder.onnx"
    export(qenc, (torch.from_numpy(img), torch.from_numpy(txt)), q_onnx,
           ["query_image", "text_input"], ["embedding"])
    export(genc, (torch.from_numpy(img),), g_onnx, ["gallery_image"], ["embedding"])

    checks = {}
    for path, ref, feeds in ((q_onnx, q_ref, {"query_image": img, "text_input": txt}),
                             (g_onnx, g_ref, {"gallery_image": img})):
        got = check_onnx(path, feeds)
        if got is None or got.shape != (1, D) or ref.shape != got.shape:
            raise RuntimeError(f"{path.name}: missing or invalid output")
        err = float(np.abs(got - ref).max())

        print(f"  {path.name}: 形状 {got.shape} | 与 torch 最大差 {err:.2e}")
        if not np.isfinite(err) or err >= 1e-4:
            raise RuntimeError(f"{path.name}: invalid export error {err}")
        with path.open("rb") as f:
            digest = hashlib.sha256()
            for chunk in iter(lambda: f.read(1048576), b""):
                digest.update(chunk)
        checks[path.name] = {"sha256": digest.hexdigest(), "max_abs_error": err}
    ok_export = True

    config = {"model_id": MODEL_ID, "revision": getattr(clip.config, "_commit_hash", None),
              "checks": checks, "internal_size": args.internal_size,
              "clip_normalize": args.clip_normalize, "alpha": args.alpha, "input_size": args.size,
              "embed_dim": D, "preprocess": f"resize{args.size},/255,CHW,无mean-std",
              "text_dtype": "int32", "opset": 17, "torch": torch.__version__}
    (run / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2),
                                     encoding="utf-8")

    metrics = {"recall_at_1": None, "recall_at_5": None, "recall_at_10": None,
               "map": None, "latency_query_ms": None, "latency_gallery_ms": None,
               "latency_sum_ms": None, "embed_dim": D, "compile_ok": False,
               "fallback_ops": None}
    note = ["recall_* 与 map 为 null：官方样例数据未取得，本轮只做时延链路"]

    if not args.run:
        print("未加 --run：只导出 ONNX 与本地自检，不提交云端任务")
    else:
        import qai_hub as hub
        devices = [d for d in hub.get_devices() if "VENTUNO Q" in d.name.upper()]
        if len(devices) != 1:
            raise SystemExit("确认设备：" + str([d.name for d in hub.get_devices()]))
        device = devices[0]
        print(f"目标设备 {device.name}")
        lat, detail = {}, {}
        for tag, path in (("query", q_onnx), ("gallery", g_onnx)):
            job = hub.submit_compile_job(model=str(path), device=device,
                                         name=f"E1_clip{args.size}_{tag}")
            print(job)
            if not job.wait().success:
                raise RuntimeError(str(job))
            prof = hub.submit_profile_job(model=job.get_target_model(), device=device,
                                          name=f"E1_clip{args.size}_{tag}_profile")
            print(prof)
            if not prof.wait().success:
                raise RuntimeError(str(prof))
            out = exp / f"{tag}_profile.json"
            prof.download_profile(str(out))
            s = summarize_profile(out)
            lat[tag] = s["estimated_inference_us"]
            detail[tag] = {"compile_job": job.job_id, "profile_job": prof.job_id,
                           "estimated_us": s["estimated_inference_us"],
                           "measured_us": s["measured_inference_us"],
                           "layer_sum_us": s["layer_sum_us"],
                           "layer_count": s["layer_count"],
                           "compute_units": {k: v["us"] for k, v in s["by_unit"].items()}}
            metrics["fallback_ops"] = metrics["fallback_ops"] or {}
            metrics["fallback_ops"][tag] = fallback_ops(out)
        detail["sum"] = {
            "estimated_ms": (lat["query"] + lat["gallery"]) / 1000,
            "sum_of_means_ms": sum(detail[k]["measured_us"]["mean"] for k in lat) / 1000,
            "sum_of_medians_ms": (detail["query"]["measured_us"]["median"]
                                   + detail["gallery"]["measured_us"]["median"]) / 1000,
        }
        (run / "timing_detail.json").write_text(
            json.dumps(detail, ensure_ascii=False, indent=2), encoding="utf-8")
        metrics["compile_ok"] = True
        metrics["latency_query_ms"] = lat["query"] / 1000
        metrics["latency_gallery_ms"] = lat["gallery"] / 1000
        metrics["latency_sum_ms"] = (lat["query"] + lat["gallery"]) / 1000
        note.append(f"estimated_inference_time 之和 {metrics['latency_sum_ms']:.3f} ms，"
                    f"两路实测中位之和 {detail['sum']['sum_of_medians_ms']:.3f} ms；"
                    f"逐层耗时不具可加性，绝对时延看实测")

    metrics["note"] = "；".join(note)
    (run / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2),
                                      encoding="utf-8")
    verdict = ("E1 双编码器导出与数值自检通过" if ok_export else "E1 导出数值自检不通过") + \
              ("，编译剖析通过" if metrics["compile_ok"] else "，未提交云端任务")
    (run / "结论.txt").write_text(verdict + "\n", encoding="utf-8")
    print(verdict)
    return 0 if ok_export else 1


if __name__ == "__main__":
    raise SystemExit(main())
