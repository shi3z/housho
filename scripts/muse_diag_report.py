#!/usr/bin/env python3
"""Muse Glimmer precision diagnosis: tables from the outputs of muse_diag_factors.py (CPU variants of reference B)
and of tests/muse_diag_dump (GPU passes). CPU only, numpy only.

  python3 -I muse_diag_report.py <factors_dir> [--gpu name=dir ...] [--ids ids.txt] [--window 2048]

The logit metric is the one of the acceptance criteria (tests/muse_test_util.h, compare): |difference| of the logits
of the ids present in both top-20 lists, reference B against the candidate.
"""
import os
import sys

import numpy as np

a = sys.argv[1:]
D = a[0]
gpu = [x.split("=", 1) for i, x in enumerate(a) if i > 0 and a[i - 1] == "--gpu"]
W = int(a[a.index("--window") + 1]) if "--window" in a else 2048
names = open(os.path.join(D, "variants.txt")).read().split()
NV = len(names)
ids = np.fromfile(os.path.join(D, "top_ids.i32"), np.int32).reshape(NV, -1, 20)
vals = np.fromfile(os.path.join(D, "top_vals.f32"), np.float32).reshape(NV, -1, 20)
T = ids.shape[1]
tok = [int(v) for v in open(a[a.index("--ids") + 1]).read().split()] if "--ids" in a else [0] * T
stats = np.fromfile(os.path.join(D, "ref_stats.f32"), np.float32).reshape(T, 3)
L = 52
err = np.fromfile(os.path.join(D, "err.f32"), np.float32).reshape(NV, L, 3, T)
norms = np.fromfile(os.path.join(D, "norms.f32"), np.float32).reshape(L, 6, T)
margin = vals[0, :, 0] - vals[0, :, 1]


def shared(ri, rv, ci, cv):
    """per position: max |d| over the shared ids, sum |d|, count, and (rank in ref, id, ref, cand) of the max"""
    eq = ri[:, :, None] == ci[:, None, :]
    d = np.abs(rv[:, :, None].astype(np.float64) - cv[:, None, :]) * eq
    mx = d.max(axis=(1, 2))
    arg = d.reshape(len(d), -1).argmax(1)
    return mx, d.sum(axis=(1, 2)), eq.sum(axis=(1, 2)), arg // 20, arg % 20


def line(label, ci, cv, lo=0, hi=None):
    hi = hi or T
    mx, sm, n, rr, rc = shared(ids[0, lo:hi], vals[0, lo:hi], ci[lo:hi], cv[lo:hi])
    flips = np.nonzero(ci[lo:hi, 0] != ids[0, lo:hi, 0])[0] + lo
    p = int(mx.argmax()) + lo
    fl = " ".join(f"{int(f)}(m={margin[f]:.4f})" for f in flips[:8])
    print(f"{label:34s} mean {sm.sum() / n.sum():.5f}  max {mx.max():.4f} @{p}  top-1 {hi - lo - len(flips)}/{hi - lo}  flips: {fl or '-'}")
    return mx


print(f"== logits against reference B (exact pass), {T} positions; shared top-20 metric")
per = {}
for v in range(1, NV):
    per[names[v]] = line(names[v], ids[v], vals[v])
    if T > W:
        line("    [0, window)", ids[v], vals[v], 0, W)
        line("    [window, T)", ids[v], vals[v], W, T)
cand = {}
for name, d in gpu:
    gi = np.fromfile(os.path.join(d, "top_ids.i32"), np.int32).reshape(-1, 20)
    gv = np.fromfile(os.path.join(d, "top_vals.f32"), np.float32).reshape(-1, 20)
    cand[name] = (gi, gv)
    per[name] = line(name, gi, gv)
    if T > W:
        line("    [0, window)", gi, gv, 0, W)
        line("    [window, T)", gi, gv, W, T)
if "rope64" in names:
    i = names.index("rope64")
    for name, (gi, gv) in cand.items():
        mx, sm, n, _, _ = shared(ids[i], vals[i], gi, gv)
        print(f"{name} against the CPU rope64 pass (reference B with float64 rotation angles): mean {sm.sum() / n.sum():.6f} max {mx.max():.5f} @{int(mx.argmax())}")
if "kv16" in names and "kv16s" in names:
    i, j = names.index("kv16"), names.index("kv16s")
    mx, sm, n, _, _ = shared(ids[i], vals[i], ids[j], vals[j])
    print(f"two float16-K/V passes against each other (kv16 vs kv16s): mean {sm.sum() / n.sum():.5f} max {mx.max():.4f} @{int(mx.argmax())}")
    for name, (gi, gv) in cand.items():
        mx, sm, n, _, _ = shared(ids[i], vals[i], gi, gv)
        print(f"{name} against the CPU kv16 pass: mean {sm.sum() / n.sum():.5f} max {mx.max():.4f} @{int(mx.argmax())}")

print("\n== distribution over positions of the per-position max |dlogit| (shared top-20)")
for k, mx in per.items():
    q = np.percentile(mx, [50, 90, 99, 99.9])
    print(f"{k:12s} p50 {q[0]:.4f} p90 {q[1]:.4f} p99 {q[2]:.4f} p99.9 {q[3]:.4f} max {mx.max():.4f}  n>0.5: {(mx > 0.5).sum()}  n>0.2: {(mx > 0.2).sum()}  n>0.05: {(mx > 0.05).sum()}"
          f"  worst positions {np.argsort(-mx)[:6].tolist()}")
key = "kv16" if "kv16" in per else list(per)[0]
mx = per[key]
lm = np.log(mx + 1e-9)
print(f"correlation of log(per-position max |d|) of {key} with: reference entropy {np.corrcoef(lm, stats[:, 0])[0, 1]:.3f}, top logit {np.corrcoef(lm, stats[:, 1])[0, 1]:.3f},"
      f" top-1/top-2 margin {np.corrcoef(lm, margin)[0, 1]:.3f}, log final hidden error {np.corrcoef(lm, np.log(err[names.index(key), L - 1, 2] + 1e-12))[0, 1]:.3f}")
for k2 in per:
    if k2 != key:
        print(f"   log-log correlation of the per-position max of {key} and {k2}: {np.corrcoef(lm, np.log(per[k2] + 1e-9))[0, 1]:.3f}")
order = np.argsort(stats[:, 0])
for lo, hi in ((0, 25), (25, 50), (50, 75), (75, 100)):
    sel = order[T * lo // 100:T * hi // 100]
    print(f"   reference entropy quartile {lo}-{hi}% (entropy {stats[sel, 0].min():.2f}..{stats[sel, 0].max():.2f} nats): {key} per-position max: mean {mx[sel].mean():.4f} max {mx[sel].max():.4f}")

print("\n== residual stream: relative L2 error against reference B per position; RMS over the positions of a range (and max)")
rng = [("all", 0, T)] + ([("[0,W)", 0, W), ("[W,T)", W, T)] if T > W else [])
hid = {names[v]: err[v] for v in range(1, NV)}
gerr = {}
if True:
    for name, d in gpu:
        cache = os.path.join(d, "err_vs_B.f32")
        if os.path.exists(cache):           # made by an earlier run of this script from the dumps
            hid[name] = gerr[name] = np.fromfile(cache, np.float32).reshape(L, 3, T)
            continue
        if not os.path.exists(os.path.join(d, "L0.xf.f32")):
            continue
        e = np.zeros((L, 3, T), np.float32)
        for l in range(L):
            for ti, (n, w) in enumerate((("att", 4096), ("xa", 6656), ("xf", 6656))):
                r = np.fromfile(os.path.join(D, f"L{l}.{n}.f32"), np.float32).reshape(T, w).astype(np.float64)
                c = np.fromfile(os.path.join(d, f"L{l}.{n}.f32"), np.float32).reshape(T, w)
                e[l, ti] = np.sqrt(((c - r) ** 2).sum(1) / (r ** 2).sum(1))
        hid[name] = gerr[name] = e
        e.tofile(os.path.join(d, "err_vs_B.f32"))
for k, e in hid.items():
    print(f"-- {k}: layer kind | after attention: " + " | ".join(n for n, _, _ in rng) + " || after feed-forward: " + " | ".join(n for n, _, _ in rng))
    for l in list(range(0, L, 4)) + [L - 2, L - 1] if L > 8 else range(L):
        row = []
        for tap in (1, 2):
            row.append(" | ".join(f"{np.sqrt((e[l, tap, lo:hi] ** 2).mean()):.2e} ({e[l, tap, lo:hi].max():.1e})" for _, lo, hi in rng))
        print(f"   L{l:<2d} {'global' if l % 4 == 3 else 'local '} | " + " || ".join(row))
    fin = e[L - 1, 2]
    print(f"   final residual: RMS {np.sqrt((fin ** 2).mean()):.2e}, median {np.median(fin):.2e}, p90 {np.percentile(fin, 90):.2e}, p99 {np.percentile(fin, 99):.2e}, max {fin.max():.2e} at position"
          f" {int(fin.argmax())}; last position {fin[-1]:.2e}; positions above 3e-3: {(fin > 3e-3).sum()} of {T}")
    print("   median over positions after feed-forward, every 4th layer: " + " ".join(f"L{l}:{np.median(e[l, 2]):.1e}" for l in range(3, L, 4)))

print("\n== the positions of the largest errors and of the argmax differences")
sp = [int(s) for s in open(os.path.join(D, "special.txt")).read().split()]
V = 202048
spl = np.fromfile(os.path.join(D, "special_logits.f32"), np.float32).reshape(NV, len(sp), V)
gsp = {name: np.fromfile(os.path.join(d, "special_logits.f32"), np.float32).reshape(len(sp), V) for name, d in gpu if os.path.exists(os.path.join(d, "special_logits.f32"))}
for si, p in enumerate(sp):
    ref = spl[0, si]
    o = np.argsort(-ref)[:20]
    print(f"position {p} (token {tok[p]}): reference top-5 " + ", ".join(f"{int(i)}:{ref[i]:.3f}" for i in o[:5]) + f"; margin {ref[o[0]] - ref[o[1]]:.4f}; entropy {stats[p, 0]:.3f} nats")
    runs = [(names[v], spl[v, si]) for v in range(1, NV)] + list((k, g[si]) for k, g in gsp.items())
    for k, lg in runs:
        if k not in ("kv16", "kv16s", "k16", "v16", "kvm14") and k not in gsp:
            continue
        oc = np.argsort(-lg)[:5]
        d = lg[o] - ref[o]
        w = int(np.abs(d).argmax())
        allv = np.abs(lg - ref)
        print(f"   {k:10s} top-5 " + ", ".join(f"{int(i)}:{lg[i]:.3f}" for i in oc) + f"; over the reference top-20: max |d| {abs(d[w]):.4f} at rank {w + 1} (id {int(o[w])}, {ref[o[w]]:.3f} -> {lg[o[w]]:.3f}),"
              f" top-1 d {d[0]:+.4f}, top-2 d {d[1]:+.4f}; all {V} logits: max {allv.max():.3f} mean {allv.mean():.4f}")
    kk = names.index("kv16") if "kv16" in names else 1
    e = err[kk, :, 2, p]
    med = np.median(err[kk, :, 2, :], axis=1)
    print(f"   kv16 residual error at this position by layer (x median of all positions): " + " ".join(f"L{l}:{e[l]:.1e}({e[l] / med[l]:.1f}x)" for l in (0, 7, 15, 23, 31, 39, 47, 51)))
    print(f"   exact pass at this position: RMS of the attention-branch output before its norm, min over layers {norms[:, 0, p].min():.3g} (layer {int(norms[:, 0, p].argmin())}; median over positions"
          f" there {np.median(norms[int(norms[:, 0, p].argmin()), 0]):.3g}); feed-forward output min {norms[:, 1, p].min():.3g}; final residual RMS {norms[L - 1, 2, p]:.3g} (median {np.median(norms[L - 1, 2]):.3g})")

print("\n== float16 cast of K and V (exact pass, CPU): " + open(os.path.join(D, "f16.txt")).readline().strip())
tot = np.zeros(9)
mk = mv = 0.0
for ln in open(os.path.join(D, "f16.txt")).read().split("\n")[1:]:
    f = ln.split()
    if len(f) == 11:
        tot[:3] += [int(f[2]), int(f[3]), int(f[4])]
        tot[3:6] += [int(f[6]), int(f[7]), int(f[8])]
        tot[6] += int(f[10])
        mk, mv = max(mk, float(f[5])), max(mv, float(f[9]))
print(f"all layers: K overflow {int(tot[0])} subnormal {int(tot[1])} to zero {int(tot[2])} max |K| {mk:.4g}; V overflow {int(tot[3])} subnormal {int(tot[4])} to zero {int(tot[5])} max |V| {mv:.4g}; elements {int(tot[6])} each")
