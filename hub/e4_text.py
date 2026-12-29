"""Adapters for the fixed external CLIP tokenizer. The SigLIP bridge is approximate."""
import json
from pathlib import Path

import open_clip
from open_clip.tokenizer import HFTokenizer, canonicalize_text
import torch
from torch import nn
from torch.nn import functional as F
from transformers import CLIPTokenizer


CLIP_REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"


def fixed_tokenizer():
    tok = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32", revision=CLIP_REVISION)
    tok.add_special_tokens({"cls_token": tok.eos_token})
    if (tok.bos_token_id, tok.eos_token_id, tok.pad_token_id) != (49406, 49407, 49407):
        raise ValueError("Unexpected external CLIP tokenizer")
    return tok


def fixed_ids(tok, texts):
    return tok(texts, padding="max_length", truncation=True, max_length=77,
               return_tensors="pt").input_ids.int()


class MobileText(nn.Module):
    def __init__(self, tower):
        super().__init__()
        self.tower = tower
        if tower.pool_type != "argmax" or tower.attn_mask is not None or tower.use_pad_mask:
            raise ValueError("Unexpected MobileCLIP2 text configuration")

    def convert(self, ids):
        # OpenAI pads with repeated EOT, open_clip uses zeros. Keep the first EOT.
        prev = torch.cat((ids[:, :1], ids[:, :-1]), 1)
        return torch.where(prev == 49407, torch.zeros_like(ids), ids)

    def forward(self, ids):
        ids = self.convert(ids)
        t = self.tower
        x = t.token_embedding(ids) + t.positional_embedding
        x = t.ln_final(t.transformer(x))
        # For one EOT, masked pooling matches selecting the argmax token.
        pooled = (x * (ids == 49407).unsqueeze(-1).float()).sum(dim=1)
        return pooled @ t.text_projection


class SiglipText(nn.Module):
    """Map each BPE piece to up to 8 native pieces, concatenate and keep 63 + EOS.

    This uses only the two public vocabularies. BPE boundaries may split a word
    differently from native whole-string tokenization. Test both before use.
    """
    def __init__(self, tower, source, native):
        super().__init__()
        self.tower = tower
        if native.eot_token_id != 1 or native.pad_token_id != 1:
            raise ValueError("Unexpected SigLIP tokenizer")
        pieces = source.batch_decode([[i] for i in range(49406)], skip_special_tokens=True)
        parts = native.tokenizer([canonicalize_text(x) for x in pieces],
                                 add_special_tokens=False, padding=False, truncation=False).input_ids
        rows = [x[:8] for x in parts] + [[], []]
        length = torch.tensor([len(x) for x in rows], dtype=torch.float32)
        table = torch.tensor([x + [1] * (8-len(x)) for x in rows], dtype=torch.int32)
        self.register_buffer("table", table)
        self.register_buffer("length", length)
        self.register_buffer("exclusive", torch.ones(77, 77).triu(1))
        self.register_buffer("offset", torch.arange(8, dtype=torch.float32))
        self.register_buffer("position", torch.arange(63, dtype=torch.float32).view(63, 1))
        self.register_buffer("end", torch.ones(1, 1, dtype=torch.int32))

    def convert(self, ids):
        # Fixed batch size 1. Unfilled positions select the BOS row, filled with 1.
        lengths = self.length[ids]
        starts = lengths @ self.exclusive
        dest = (starts.unsqueeze(-1) + self.offset)
        dest = torch.where(self.offset < lengths.unsqueeze(-1), dest, dest + 1024.)
        match = (self.position == dest.view(1, -1)).float()
        index = torch.argmax(match, dim=1)
        out = torch.index_select(self.table[ids].reshape(-1), 0, index)
        return torch.cat((out.view(1, 63), self.end), 1)

    def forward(self, ids):
        return self.tower(self.convert(ids))


class Query(nn.Module):
    def __init__(self, image, text, alpha):
        super().__init__()
        self.image, self.text, self.alpha = image, text, alpha

    def forward(self, query_image, text_input):
        return self.alpha * self.image(query_image) + (1-self.alpha) * F.normalize(
            self.text(text_input), dim=-1)


def make_query(img, model, cfg, cache):
    from e4_tower_screening import class_name_map, INDEX
    fixed = fixed_tokenizer()
    if cfg["model_key"] == "siglip_b16":
        folder = cache / "siglip_tokenizer"
        if not (folder / "tokenizer.json").is_file():
            from huggingface_hub import snapshot_download
            folder = Path(snapshot_download(cfg["repo"], revision=cfg["revision"],
                          allow_patterns=["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"]))
        native = HFTokenizer(str(folder), context_length=64, clean="canonicalize")
        text = SiglipText(model.text, fixed, native)
    else:
        native = open_clip.get_tokenizer(cfg["model"])
        text = MobileText(model.text)
    cmap = class_name_map()
    records = json.loads(INDEX.read_text(encoding="utf8"))["records"]
    classes = sorted({cmap[r["super_class_id"]] for r in records})
    other = ["mug", "water bottle", "tumbler", "backpack", "earbuds", "sneakers",
             "keys", "multicolored notebook", "headphones", "thermos", "umbrella"]
    names = classes + other
    ids = fixed_ids(fixed, names)
    ref = native(names).int()
    with torch.no_grad():
        actual = torch.cat([text.convert(row[None]) for row in ids])
        err = max(float((F.normalize(text(row[None]), dim=-1) -
                         model.encode_text(row2[None], normalize=True)).abs().max())
                  for row, row2 in zip(ids[:3], actual[:3]))
        if err >= 1e-4 or not torch.isfinite(torch.tensor(err)):
            raise ValueError("unexpected text encoder drift")
    diff = (actual != ref).any(dim=1).tolist()
    checks = {"encoder_error_same_ids": err, "scene_classes": len(classes),
              "scene_mismatches": [n for n,d in zip(classes, diff) if d],
              "extra_examples": len(other),
              "extra_mismatches": [n for n,d in zip(other, diff[len(classes):]) if d]}
    print(checks, flush=True)
    samples = fixed_ids(fixed, ["mug", "water bottle"])
    return Query(img, text, cfg["alpha"]), list(samples.split(1)), checks
