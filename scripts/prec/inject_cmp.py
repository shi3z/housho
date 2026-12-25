#!/usr/bin/env python3
"""Muse Glimmer precision study, task 3: reverse injection (CPU only).

  python3 -I inject_cmp.py <exact_dump_dir> <inject_dump_dir> <chained_dump_dir> <positions.txt> <layers: 19-23,25-27,...> [out.json]

<inject_dump_dir>: a GPU pass in which the listed layers ran on the EXACT pass's residual (tests/muse_diag_dump
--inject): the difference of its outputs to the exact pass at the same layer is the error the GPU layer creates by
itself (first appearance). <chained_dump_dir>: the ordinary GPU pass (inherited + own error). Per layer and point
(k, v, att, xa, xf): relative L2 error per position: median, p99, max over all positions and the values at the problem
positions, for the injected and for the chained pass; and ratio chained / injected (how much is inherited).
"""
import json
import sys

import numpy as np

ex, inj, ch, posf, layers = sys.argv[1:6]
groups = {ln.split()[0]: [int(v) for v in ln.split()[1].split(",")] for ln in open(posf) if ln.strip()}
prob = groups["problem"]
L = []
for part in layers.split(","):
    a, _, b = part.partition("-")
    L += list(range(int(a), int(b or a) + 1))
W = {"k": 256, "v": 256, "att": 4096, "xa": 6656, "xf": 6656}
out = {"problem": prob, "layers": {}}


def rel(d, il, n):
    r = np.memmap(f"{ex}/L{il}.{n}.f32", np.float32, "r").reshape(-1, W[n]).astype(np.float64)
    g = np.memmap(f"{d}/L{il}.{n}.f32", np.float32, "r").reshape(-1, W[n]).astype(np.float64)
    return np.linalg.norm(g - r, axis=1) / np.maximum(np.linalg.norm(r, axis=1), 1e-300)


print("relative error x1e-4: [injected: median p99 max@pos | problem positions] [chained: median p99 max | problem positions]")
for il in L:
    out["layers"][il] = {}
    for n in ("k", "v", "att", "xa", "xf"):
        a, c = rel(inj, il, n), rel(ch, il, n)
        out["layers"][il][n] = {"injected": [float(np.median(a)), float(np.quantile(a, 0.99)), float(a.max()), int(a.argmax())], "injected_problem": [float(a[p]) for p in prob],
                                "chained": [float(np.median(c)), float(np.quantile(c, 0.99)), float(c.max()), int(c.argmax())], "chained_problem": [float(c[p]) for p in prob]}
        print(f"L{il:2d} {n:3s} inj {np.median(a) * 1e4:6.2f} {np.quantile(a, 0.99) * 1e4:7.2f} {a.max() * 1e4:8.2f}@{a.argmax():4d} | " + " ".join(f"{a[p] * 1e4:6.2f}" for p in prob) +
              f" || chained {np.median(c) * 1e4:6.2f} {np.quantile(c, 0.99) * 1e4:8.2f} {c.max() * 1e4:8.1f} | " + " ".join(f"{c[p] * 1e4:7.1f}" for p in prob))
if len(sys.argv) > 6:
    json.dump(out, open(sys.argv[6], "w"))
