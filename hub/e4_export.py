"""E4 zero-shot export. Local only. Use e4_profile.py for AI Hub."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import open_clip
import onnxruntime as ort
import timm
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
from e4_tower_screening import CANDIDATES

# HF repository suffix, fixed revision, open_clip_model.safetensors sha256, prescreen alpha
WEIGHTS = {
    "mobileclip2_s0": ("MobileCLIP2-S0-OpenCLIP", "095906d28bf54d7584dc411e8ffe448f34289e05",
                       "ab91a1a0c4330d6b1913e24d5035dfdea15423316aaec649610c6b1c6ddd0e95", .9),
    "mobileclip2_s2": ("MobileCLIP2-S2-OpenCLIP", "ac6b37c8fc40b62b623d09ed228a6f0c9bc29fe6",
                       "92f6bdcf3665a31eb05b83e41e3de665055a9dfe2f8ed8274fcf7ee08c692d68", .8),
    "siglip_b16": ("ViT-B-16-SigLIP", "41f575766f40e752fdd1383e9565b7f02388c1c4",
                   "81942ea8c09b9e41963357cca5d2682118bf7eb7491c2ae51a28bc4f4f95b194", .9),
}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(key, cache):
    name, tag, _, _ = CANDIDATES[key]
    repo, rev, digest, alpha = WEIGHTS[key]
    path = cache / (repo + ".safetensors")
    if not path.is_file():
        from huggingface_hub import hf_hub_download
        path = Path(hf_hub_download("timm/" + repo, "open_clip_model.safetensors", revision=rev))
    if sha(path) != digest:
        raise ValueError("Weight mismatch")
    spec = open_clip.get_pretrained_cfg(name, tag)
    if spec["hf_hub"].strip("/") != "timm/" + repo:
        raise ValueError("Pretrained tag mapping changed")
    expected = (.5, .5) if key == "siglip_b16" else (0., 1.)
    if any(tuple(spec[k]) != (val,)*3 for k, val in zip(("mean", "std"), expected)):
        raise ValueError("Internal preprocessing differs from the selected checkpoint")
    model = open_clip.create_model(name, pretrained=str(path)).eval()
    return model, dict(model_key=key, model=name, pretrained=tag, revision=rev,
                       weights_sha256=digest, repo="timm/" + repo, alpha=alpha,
                       resize="bilinear", external=512, internal=224, embed_dim=model.embed_dim,
                       mean=spec["mean"], std=spec["std"], torch=str(torch.__version__),
                       timm=timm.__version__, open_clip=open_clip.__version__, ort=ort.__version__)


class Image(nn.Module):
    def __init__(self, visual, cfg):
        super().__init__()
        self.visual = visual
        self.siglip = cfg["model_key"] == "siglip_b16"

    def forward(self, image):
        x = F.interpolate(image, size=(224, 224), mode="bilinear", align_corners=False)
        if self.siglip:
            x = (x - .5) * 2.
        return F.normalize(self.visual(x), dim=-1)


def export(key, side, cache, suffix):
    run = ROOT / "runs" / f"e04_{key}_{suffix}_s0"
    dest = run / "exports"
    dest.mkdir(exist_ok=True, parents=True)
    path = dest / (side + ".onnx")
    manifest = dest / (side + "_config.json")
    if manifest.exists():
        raise FileExistsError(manifest)
    torch.manual_seed(0)
    torch.set_num_threads(4)
    torch.backends.mha.set_fastpath_enabled(False)
    model, cfg = load(key, cache)
    img = Image(model.visual, cfg).eval()
    inputs = [(torch.rand(1, 3, 512, 512),) for _ in range(2)]
    names = [side + "_image"]
    encoder = img
    if side == "query":
        from e4_text import make_query
        encoder, texts, checks = make_query(img, model, cfg, cache)
        cfg["text_checks"] = checks
        inputs = [(x[0], t) for x, t in zip(inputs, texts, strict=True)]
        names.append("text_input")
    encoder.eval()
    with torch.no_grad():
        ref = [encoder(*x).numpy() for x in inputs]
        cfg["reparameterize"] = key.startswith("mobileclip")
        if cfg["reparameterize"]:
            timm.models.reparameterize_model(model.visual, inplace=True)
        torch.onnx.export(encoder, inputs[0], str(path), input_names=names, output_names=["embedding"],
                          opset_version=17, dynamo=False, do_constant_folding=True)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    cfg["inputs"] = {x.name: [x.type, x.shape] for x in sess.get_inputs()}
    schema = {side + "_image": ["tensor(float)", [1, 3, 512, 512]]}
    if side == "query":
        schema["text_input"] = ["tensor(int32)", [1, 77]]
    if cfg["inputs"] != schema:
        raise ValueError("Unexpected ONNX input name, dtype or shape")
    errors = []
    for args, expected in zip(inputs, ref, strict=True):
        feeds = dict(zip(names, [t.numpy() for t in args], strict=True))
        got = sess.run(None, feeds)[0]
        err = float(np.max(np.abs(got - expected)))
        if got.shape != (1, cfg["embed_dim"]) or not np.isfinite(err) or err >= 1e-4:
            raise ValueError((got.shape, err))
        errors.append(err)
    cfg.update(onnx_sha256=sha(path), opset=17, max_abs_error=max(errors), side=side,
               run_id=run.name, bytes=path.stat().st_size)
    manifest.write_text(json.dumps(cfg, indent=2), encoding="utf8")
    print(key, side, "ORT OK", cfg["inputs"], cfg["max_abs_error"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--models", choices=list(WEIGHTS), nargs="+", default=list(WEIGHTS))
    p.add_argument("--side", choices=["query", "gallery"], required=True)
    p.add_argument("--cache", type=Path, default=ROOT / "runs" / "_e4weights")
    p.add_argument("--suffix", default="pre224")
    args = p.parse_args()
    if not args.suffix.isalnum():
        p.error("Use an alphanumeric variant")
    for key in args.models:
        export(key, args.side, args.cache, args.suffix)
