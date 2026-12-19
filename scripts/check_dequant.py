#!/usr/bin/env python3
"""Compare the native GGUF decoder with the gguf Python package.

usage: native_gguf_dump model.gguf | check_dequant.py <gguf-py directory> model.gguf

Each input line is `tensor type first count v0 v1 ...` from the native reader. The same
elements are decoded here with gguf.quants and must be bit-identical as float32.
"""
import glob
import sys

import numpy as np

sys.path.insert(0, sys.argv[1])
import gguf  # noqa: E402
from gguf import quants  # noqa: E402

path = sys.argv[2]
parts = sorted(glob.glob(path.replace("-00001-of-", "-*-of-"))) if "-00001-of-" in path else [path]
tensors = {}
for p in parts:
    for t in gguf.GGUFReader(p).tensors:
        tensors[t.name] = t

bad = 0
for line in sys.stdin:
    f = line.split()
    name, tname, first, count = f[0], f[1], int(f[2]), int(f[3])
    native = np.array(f[4:], dtype=np.float32)
    t = tensors[name]
    block, size = gguf.GGML_QUANT_SIZES[t.tensor_type]
    raw = np.asarray(t.data).reshape(-1).view(np.uint8)
    chunk = raw[first // block * size:(first + count) // block * size]
    T = gguf.GGMLQuantizationType
    if t.tensor_type == T.F32:
        ref = chunk.view(np.float32)
    elif t.tensor_type == T.F16:
        ref = chunk.view(np.float16).astype(np.float32)
    elif t.tensor_type == T.BF16:
        # bfloat16 is the upper half of a float32
        ref = (chunk.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    else:
        ref = quants.dequantize(chunk.reshape(-1, size), t.tensor_type).reshape(-1).astype(np.float32)
    same = np.array_equal(native, ref)
    maxd = float(np.max(np.abs(native - ref))) if native.size == ref.size else float("nan")
    print(f"{'ok  ' if same else 'DIFF'} {tname:7s} {name:40s} {count} elements, max|d|={maxd:.3g}")
    bad += not same
sys.exit(1 if bad else 0)
