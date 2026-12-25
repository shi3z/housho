#!/usr/bin/env python3
"""Precision study: quick screen of runs by the final residual only (no logits; seconds).
  python3 quick_hidden.py <exact dir> NAME=DIR ...     (final.f32 or L51.xf.f32, [T][6656] float32)
Per run: relative L2 of the difference to the exact pass over all positions together, per-position median / p99 /
max, number of positions above 3e-3 and 1e-2."""
import os
import sys

import numpy as np

D = 6656


def load(d):
    f = os.path.join(d, "final.f32")
    if not os.path.exists(f):
        f = os.path.join(d, "L51.xf.f32")
    return np.fromfile(f, np.float32).reshape(-1, D).astype(np.float64)


e = load(sys.argv[1])
den = (e ** 2).sum(-1)
print("| run | all positions | median | p99 | max (position) | positions > 3e-3 | > 1e-2 |\n|---|---|---|---|---|---|---|")
for a in sys.argv[2:]:
    n, d = a.split("=", 1)
    if not (os.path.exists(os.path.join(d, "final.f32")) or os.path.exists(os.path.join(d, "L51.xf.f32"))):
        print(f"| {n} | missing |")
        continue
    num = ((load(d) - e) ** 2).sum(-1)
    r = np.sqrt(num / den)
    print(f"| {n} | {np.sqrt(num.sum() / den.sum()):.2e} | {np.median(r):.2e} | {np.quantile(r, 0.99):.2e} | {r.max():.2e} ({int(r.argmax())}) | {(r > 3e-3).sum()} | {(r > 1e-2).sum()} |")
