#!/usr/bin/env python3
"""Step 1 の追加分析: 言い換えの組と多義語の組を、概念の重なりで区別できるか。"""
import numpy as np
import common
import step1

enc = common.Encoder("mps")
meta = enc.model.concept_dict
pairs = [(k, n, a, b) for k, ps in step1.PAIRS.items() for n, a, b in ps]
concepts, emb = enc([t for p in pairs for t in p[2:]])


def auc(same, differ):
    """言い換えの組が多義語の組より高くなる割合 (0.5 は区別できないのと同じ)"""
    return np.mean([(s > d) + 0.5 * (s == d) for s in same for d in differ])


def sim(x, y, mode):
    keep = lambda c: mode.endswith("all") or meta[c].get("category") != "language_structure"
    if mode.startswith("binary"):
        a, b = ({c for c, v in z if v > 0.92278 and keep(c)} for z in (x, y))
        return len(a & b) / max(len(a | b), 1)
    a, b = ({c: v for c, v in z if keep(c)} for z in (x, y))
    dot = sum(v * b.get(c, 0) for c, v in a.items())
    return dot / (np.linalg.norm(list(a.values())) * np.linalg.norm(list(b.values())))


for mode in ("binary-all", "binary-nolang", "scores-all", "scores-nolang", "embedding"):
    values = {"same": [], "differ": []}
    for i, (kind, *_) in enumerate(pairs):
        x, y = 2 * i, 2 * i + 1
        values[kind].append(float(emb[x] @ emb[y]) if mode == "embedding" else sim(concepts[x], concepts[y], mode))
    print(f"{mode:14} same={np.mean(values['same']):.3f} differ={np.mean(values['differ']):.3f} auc={auc(values['same'], values['differ']):.2f}")
