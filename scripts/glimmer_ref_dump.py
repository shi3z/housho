#!/usr/bin/env python3
"""Reference values for the native Glimmer engine, from the official transformers implementation (test time only,
never on the engine's path).

Writes, for a fixed prompt: the token ids, the embedding output, the residual stream after chosen layers, the
final-norm output and the logits of every position (float32, raw little-endian), plus a JSON index.

  CUDA_VISIBLE_DEVICES=5 python3 scripts/glimmer_ref_dump.py <checkpoint dir> <out dir> [prompt file]
"""
import json
import sys

import numpy as np
import torch
from transformers import AutoTokenizer
from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerForConditionalGeneration

LAYERS = [0, 3, 4, 25, 50]   # first S layer, first F layer, middle, near the end (hidden_states[-1] is after the final norm)

DEFAULT_PROMPT = (
    "def fibonacci(n):\n    if n < 2:\n        return n\n    return fibonacci(n - 1) + fibonacci(n - 2)\n\n"
    "The quick brown fox jumps over the lazy dog. 吾輩は猫である。名前はまだ無い。"
)


def main():
    ckpt, out = sys.argv[1], sys.argv[2]
    text = open(sys.argv[3]).read() if len(sys.argv) > 3 else DEFAULT_PROMPT
    import os
    os.makedirs(out, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(ckpt)
    ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids
    print("tokens:", ids.shape[1])

    model = MuseGlimmerForConditionalGeneration.from_pretrained(ckpt, dtype=torch.bfloat16, device_map={"": 0})
    model.eval()
    with torch.no_grad():
        o = model(input_ids=ids.cuda(), output_hidden_states=True, use_cache=False)
    hs = o.hidden_states   # [embeddings, after layer 0, ..., after layer N-1 (last one is after the final norm in HF)]
    print("hidden_states:", len(hs))

    def save(name, t):
        a = t.float().cpu().numpy().astype(np.float32)
        a.tofile(f"{out}/{name}.f32")
        return list(a.shape)

    index = {"tokens": ids[0].tolist(), "files": {}}
    index["files"]["embed"] = save("embed", hs[0][0])
    for l in LAYERS:
        index["files"][f"layer{l}"] = save(f"layer{l}", hs[l + 1][0])
    index["files"]["logits"] = save("logits", o.logits[0][-64:])   # the last 64 positions
    np.array(index["tokens"], dtype=np.int32).tofile(f"{out}/tokens.i32")
    json.dump(index, open(f"{out}/index.json", "w"), indent=1)
    print("done", out)


if __name__ == "__main__":
    main()
