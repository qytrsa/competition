"""Run the exported, uncompiled ONNX pair on the corrected scene index."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image
import torch
from torch.nn import functional as F

from e4_export import ROOT, WEIGHTS, sha, load
from e4_text import fixed_ids, fixed_tokenizer, make_query
from e4_tower_screening import class_name_map, INDEX, preprocess_image
import recall
import recall_swapaware


@torch.no_grad()
def compare_resize(key, paths, tokens, pos, cache):
    """Paired CPU comparison. Change only the image path in the same unfused model."""
    model, cfg = load(key, cache)
    torch.set_num_threads(4)
    torch.backends.mha.set_fastpath_enabled(False)
    encoder, _, checks = make_query(torch.nn.Identity(), model, cfg, cache)
    if checks["scene_mismatches"]:
        raise ValueError("Text mismatch on scene classes")
    unique, inverse = np.unique(tokens, axis=0, return_inverse=True)
    text = torch.cat([encoder.text(torch.from_numpy(row[None])) for row in unique])
    text = F.normalize(text, dim=-1).numpy()[inverse.reshape(-1)]
    interp = Image.Resampling.BICUBIC if key == "siglip_b16" else Image.Resampling.BILINEAR
    alpha = cfg["alpha"]
    out = {}
    for direct in (True, False):
        features = {}
        for side, files in paths.items():
            chunks = []
            for i in range(0, len(files), 8):
                batch = files[i:i+8]
                if direct:
                    x = torch.from_numpy(np.stack([preprocess_image(
                        f, 224, cfg["mean"], cfg["std"], interp) for f in batch]))
                else:
                    x = torch.from_numpy(np.stack([preprocess_image(
                        f, 512, (0,)*3, (1,)*3, Image.Resampling.BICUBIC) for f in batch]))
                    x = F.interpolate(x, (224, 224), mode="bilinear", align_corners=False)
                    if key == "siglip_b16":
                        x = (x - .5) * 2
                chunks.append(model.encode_image(x, normalize=True).numpy())
            features[side] = np.concatenate(chunks)
        args = (alpha * features["query"] + (1-alpha) * text, features["gallery"], pos)
        out["direct_224" if direct else "external_512_internal_224"] = dict(
            map=recall.map_at_all(*args), recall_at_10=recall.recall_at_k(*args)[10])
    return out


def evaluate(key, suffix, tok, compare=False):
    run = ROOT / "runs" / f"e04_{key}_{suffix}_s0"
    if not run.is_dir():
        raise FileNotFoundError("Export the model first")
    records = json.loads(INDEX.read_text(encoding="utf8"))["records"]
    labels = recall_swapaware.build(records)
    if labels["label_mode"] != "swap_aware" or labels["issues"]:
        raise ValueError("Need complete labels")
    paths = dict(zip(("gallery", "query"), recall.image_paths(
        "scenes", labels["gallery"], [r["query"] for r in records])))
    names = class_name_map()
    tokens = fixed_ids(tok, [names[r["super_class_id"]] for r in records]).numpy()
    if compare:
        stats = compare_resize(key, paths, tokens, labels["q2pos"], ROOT / "runs" / "_e4weights")
        stats.update(index_sha256=sha(INDEX), model_key=key, weights_sha256=WEIGHTS[key][2],
                     alpha=WEIGHTS[key][3])
        (run/"resize_check.json").write_text(json.dumps(stats,indent=2),encoding="utf8")
        print(key, stats, flush=True)
        return
    options = ort.SessionOptions()
    options.intra_op_num_threads = 5
    sizes = Counter()
    vectors, hashes = {}, {}
    for side, files in paths.items():
        fn = run / "exports" / (side + ".onnx")
        cfg = json.loads(fn.with_name(side + "_config.json").read_text())
        hashes[side] = sha(fn)
        if (hashes[side] != cfg["onnx_sha256"] or cfg["model_key"] != key
                or cfg["weights_sha256"] != WEIGHTS[key][2] or cfg["alpha"] != WEIGHTS[key][3]):
            raise ValueError("Model changed")
        sess = ort.InferenceSession(str(fn), sess_options=options, providers=["CPUExecutionProvider"])
        outputs = []
        for i, path in enumerate(files):
            with Image.open(path) as im:
                sizes[str(im.size)] += 1
                x = np.asarray(im.convert("RGB").resize((512,512)), dtype=np.float32) / 255
            feeds = {side + "_image": x.transpose(2,0,1)[None]}
            if side == "query":
                feeds["text_input"] = tokens[i:i+1]
            outputs.append(sess.run(None, feeds)[0])
        vectors[side] = np.concatenate(outputs)
        del sess
    args = (vectors["query"], vectors["gallery"], labels["q2pos"])
    result = {f"recall_at_{k}": v for k,v in recall.recall_at_k(*args).items()}
    result.update(map=recall.map_at_all(*args), alpha=cfg["alpha"], n_query=len(tokens),
                  n_gallery=len(paths["gallery"]), label_mode=labels["label_mode"],
                  index_sha256=sha(INDEX), onnx_sha256=hashes, source_sizes=dict(sizes),
                  scope="local ONNX Runtime CPU, synthetic scenes, prior to compilation")
    (run/"eval_onnx.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    print(key, result["map"], result["recall_at_10"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--models", choices=list(WEIGHTS), nargs="+", default=list(WEIGHTS))
    p.add_argument("--suffix", default="pre224")
    p.add_argument("--compare-resize", action="store_true")
    args = p.parse_args()
    if not args.suffix.isalnum():
        p.error("Use an alphanumeric variant")
    tok = fixed_tokenizer()
    for key in args.models:
        evaluate(key, args.suffix, tok, args.compare_resize)
