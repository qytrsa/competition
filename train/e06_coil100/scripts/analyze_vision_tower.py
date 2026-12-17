# -*- coding: utf-8 -*-
"""T6 前置：统计 CLIP ViT-B/32 视觉塔的模块级参数量，供 E8 剪枝方案选点。

用法
  python scripts/analyze_vision_tower.py
输出 reports/pruning_structure_analysis.json
"""
import json
import os
import sys
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ["USE_HUB_KERNELS"] = "NO"
sys.path.insert(0, str(LAB / "scripts"))

import torch                                                              # noqa: E402
from transformers import CLIPModel                                        # noqa: E402


def n(mod):
    if mod is None:
        return 0
    if isinstance(mod, torch.nn.Parameter):
        return mod.numel()
    return sum(p.numel() for p in mod.parameters())


def main():
    clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32", local_files_only=True)
    v = clip.vision_model
    enc = v.encoder
    cfg = v.config
    layer0 = enc.layers[0]
    per_layer = {
        "self_attn(q,k,v,out)": n(layer0.self_attn),
        "layer_norm1": n(layer0.layer_norm1),
        "mlp(fc1+fc2)": n(layer0.mlp),
        "layer_norm2": n(layer0.layer_norm2),
        "total": n(layer0),
    }
    out = {
        "vision_hidden": cfg.hidden_size, "layers": cfg.num_hidden_layers,
        "heads": cfg.num_attention_heads, "head_dim": cfg.hidden_size // cfg.num_attention_heads,
        "mlp_intermediate": cfg.intermediate_size, "patch": cfg.patch_size,
        "tokens": (cfg.image_size // cfg.patch_size) ** 2 + 1,
        "components": {
            "patch_embedding": n(v.embeddings.patch_embedding),
            "class_embedding": n(v.embeddings.class_embedding),
            "position_embedding": n(v.embeddings.position_embedding),
            "pre_layrnorm": n(v.pre_layrnorm),
            "encoder_layers_total": n(enc.layers),
            "post_layernorm": n(v.post_layernorm),
            "visual_projection": n(clip.visual_projection),
            "text_tower_total": n(clip.text_model) + n(clip.text_projection),
            "whole_model": n(clip),
        },
        "per_layer_sample": per_layer,
        "text": {"layers": clip.text_model.config.num_hidden_layers,
                 "hidden": clip.text_model.config.hidden_size,
                 "max_len": clip.text_model.config.max_position_embeddings,
                 "vocab": clip.text_model.config.vocab_size},
    }
    out["checks"] = {
        "one_layer_is_1_over_12_of_encoder": round(n(enc.layers) / 12 / n(layer0), 4),
        "attn_share_in_layer": round(n(layer0.self_attn) / n(layer0), 4),
        "mlp_share_in_layer": round(n(layer0.mlp) / n(layer0), 4),
    }
    p = LAB / "reports" / "pruning_structure_analysis.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print(f"\n写出 {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
