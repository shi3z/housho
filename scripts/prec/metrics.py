#!/usr/bin/env python3
"""Muse Glimmer precision study: multi-dimensional comparison of runs against a reference pass (CPU only).

  CUDA_VISIBLE_DEVICES= python3 -I metrics.py <model.gguf> <study_tools_dir> <out.json> --ref REF_DIR NAME=DIR[,head16] [...]
        [--threads 16] [--draws 32] [--ranges name:a-b,name:a-b]

A run / the reference is a directory with the final residual of every position: final.f32 (scripts/prec/emu.py) or
L51.xf.f32 (tests/muse_diag_dump --dump). The logits are that residual through the output norm and the exact float32
output matrix; with ",head16" (or meta.json "head16": true, or a GPU dump made with Tensor-Core linears: say so with
",head16") the head's input is rounded to float16 first, which is what the Tensor-Core head does (the remaining
difference to the GPU's own logits is printed as "head_check" when the directory has top_vals.f32).

Per run and per range of positions (default: all):
  fixed-limit metric   |dlogit| over the ids in BOTH top-20 lists: mean, max (the limits of the project use this one)
  ref-top-20 metric    |dlogit| at the reference's top-20 ids: mean, RMS, p99, p99.9, max
  top-1                agreement; flips with their reference margin
  rank inversions      adjacent pairs of the reference top-20, by reference gap bucket: share that swapped order
  full distribution    KL(ref || run), Jensen-Shannon, total variation (softmax over the vocabulary, temperature 1)
  official sampling    temperature 1, top_k 64, then top_p 0.95: total variation and JS of the two sampling
                       distributions; equality of the top-k and top-p candidate sets; the PROBABILITY MASS (full
                       softmax of the reference / of the run) of the candidates that are in one top-k set only
  sampled token        equal with the same uniform numbers (--draws per position): candidates in descending
                       probability ("sample") and in token-id order ("sample_id")
"""
import json
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import torch

args = sys.argv[1:]
path, tools_dir, out_path = args[:3]
opt = {"--threads": "16", "--draws": "32", "--ranges": "", "--ref": ""}
for i, a in enumerate(args):
    if a in opt:
        opt[a] = args[i + 1]
runs = dict(a.split("=", 1) for a in args[3:] if "=" in a and not a.startswith("--"))
sys.path.insert(0, tools_dir)
import torch_ref as R  # noqa: E402
from gguf import GGUFReader  # noqa: E402

K, P, DRAWS = 64, 0.95, int(opt["--draws"])
LIVE = 1e-3                            # "live" candidate: reference probability >= LIVE (additional view, not a limit)
BUCKETS = [0.0, 0.01, 0.05, 0.2, 1.0, float("inf")]
torch.set_num_threads(int(opt["--threads"]))
torch.set_grad_enabled(False)
r = GGUFReader(path, "r")
ts = {t.name: t for t in r.tensors}
logit_scale = float(r.fields["muse-glimmer.logit_scale"].parts[-1][0])
softcap = float(r.fields["muse-glimmer.final_logit_softcapping"].parts[-1][0])
w_out = R.dequant_q4k(ts["output.weight"]).T.contiguous()
g_out = R.f32(ts["output_norm.weight"])


def final(spec):
    d, _, flag = spec.partition(",")
    h16 = flag == "head16"
    if os.path.exists(os.path.join(d, "meta.json")):
        h16 = h16 or bool(json.load(open(os.path.join(d, "meta.json"))).get("head16"))
    f = os.path.join(d, "final.f32")
    if not os.path.exists(f):
        f = os.path.join(d, "L51.xf.f32")
    return torch.from_numpy(np.fromfile(f, np.float32).reshape(-1, R.D)), h16, d


def head(x, h16):
    y = R.rms(x, R.EPS) * g_out
    if h16:
        y = y.half().float()
    return (torch.tanh((y @ w_out) * logit_scale / softcap) * softcap).double()


def sampling(lg):
    val, idx = torch.topk(lg, K, dim=-1)
    pr = torch.softmax(val, dim=-1)
    cum = pr.cumsum(-1)
    keep = (cum - pr) < P
    pr = pr * keep
    return idx, pr / pr.sum(-1, keepdim=True), keep


def xlogy(p, q):
    return torch.where(p > 0, p * (p.clamp_min(1e-300).log() - q.clamp_min(1e-300).log()), torch.zeros_like(p)).sum(-1)


xe, he, _ = final(opt["--ref"])
T = xe.shape[0]
X = {n: final(s) for n, s in runs.items()}
U = torch.rand((T, DRAWS), generator=torch.Generator().manual_seed(20261225), dtype=torch.float64)
keys = ("kl", "js", "tv", "s_js", "s_tv", "topk_set", "topp_set", "argmax", "sample", "sample_id", "mass_ref_only", "mass_run_only", "topp_mass_ref_only", "head_check",
        "lim_sum", "lim_cnt", "lim_max", "r20_max", "margin", "hid", "hid_num", "hid_den", "live_max", "live_sum", "live_cnt")
acc = {n: {k: [] for k in keys} for n in runs}
r20 = {n: [] for n in runs}            # |d| at the reference top-20 ids, [T][20]
inv = {n: [] for n in runs}            # (gap, swapped) of adjacent reference pairs
for b in range(0, T, 128):
    le = head(xe[b:b + 128], he)
    lpe = torch.log_softmax(le, -1)
    pe = lpe.exp()
    ie, se, ke = sampling(le)
    de = torch.zeros_like(le).scatter_(1, ie, se)
    tok_e = torch.gather(ie, 1, torch.searchsorted(se.cumsum(-1).contiguous(), U[b:b + 128].contiguous()).clamp_max(K - 1))
    tid_e = torch.searchsorted(de.cumsum(-1).contiguous(), U[b:b + 128].contiguous()).clamp_max(de.shape[1] - 1)
    ve20, ie20 = ie[:, :20], None
    ve20 = torch.gather(le, 1, ie[:, :20])
    in_e = torch.zeros_like(le, dtype=torch.bool).scatter_(1, ie, True)
    in_e20 = torch.zeros_like(le, dtype=torch.bool).scatter_(1, ie[:, :20], True)
    for n, (xr, hr, d) in X.items():
        a = acc[n]
        lr = head(xr[b:b + 128], hr)
        lpr = torch.log_softmax(lr, -1)
        prr = lpr.exp()
        m = 0.5 * (pe + prr)
        lm = m.log()
        a["kl"].append((pe * (lpe - lpr)).sum(-1))
        a["js"].append(0.5 * (pe * (lpe - lm)).sum(-1) + 0.5 * (prr * (lpr - lm)).sum(-1))
        a["tv"].append(0.5 * (pe - prr).abs().sum(-1))
        ir, sr, kr = sampling(lr)
        dr = torch.zeros_like(le).scatter_(1, ir, sr)
        dm = 0.5 * (de + dr)
        a["s_js"].append(0.5 * xlogy(de, dm) + 0.5 * xlogy(dr, dm))
        a["s_tv"].append(0.5 * (de - dr).abs().sum(-1))
        in_r = torch.zeros_like(le, dtype=torch.bool).scatter_(1, ir, True)
        a["topk_set"].append((in_e == in_r).all(-1).double())
        a["mass_ref_only"].append((pe * (in_e & ~in_r)).sum(-1))
        a["mass_run_only"].append((prr * (in_r & ~in_e)).sum(-1))
        a["topp_set"].append(((de > 0) == (dr > 0)).all(-1).double())
        a["topp_mass_ref_only"].append((de * (dr == 0)).sum(-1))
        a["argmax"].append((ie[:, 0] == ir[:, 0]).double())
        a["margin"].append(ve20[:, 0] - ve20[:, 1])
        tok_r = torch.gather(ir, 1, torch.searchsorted(sr.cumsum(-1).contiguous(), U[b:b + 128].contiguous()).clamp_max(K - 1))
        a["sample"].append((tok_e == tok_r).double().mean(-1))
        tid_r = torch.searchsorted(dr.cumsum(-1).contiguous(), U[b:b + 128].contiguous()).clamp_max(dr.shape[1] - 1)
        a["sample_id"].append((tid_e == tid_r).double().mean(-1))
        vr20 = torch.gather(lr, 1, ie[:, :20])
        dd = (vr20 - ve20).abs()
        r20[n].append(dd)
        a["r20_max"].append(dd.amax(-1))
        live = (torch.gather(pe, 1, ie[:, :20]) >= LIVE).double()   # candidates that carry reference probability
        a["live_max"].append((dd * live).amax(-1)), a["live_sum"].append((dd * live).sum(-1)), a["live_cnt"].append(live.sum(-1))
        hn = (xr[b:b + 128].double() - xe[b:b + 128].double()).pow(2).sum(-1)
        hd = xe[b:b + 128].double().pow(2).sum(-1)
        a["hid"].append((hn / hd).sqrt()), a["hid_num"].append(hn), a["hid_den"].append(hd)
        in_r20 = torch.zeros_like(le, dtype=torch.bool).scatter_(1, ir[:, :20], True)
        both = torch.gather(in_r20, 1, ie[:, :20])                 # reference top-20 ids that are in the run's top-20
        a["lim_sum"].append((dd * both).sum(-1)), a["lim_cnt"].append(both.double().sum(-1)), a["lim_max"].append((dd * both).amax(-1))
        gap = ve20[:, :-1] - ve20[:, 1:]
        inv[n].append(torch.stack([gap, (vr20[:, :-1] < vr20[:, 1:]).double()], -1))
        tv_path = os.path.join(d, "top_vals.f32")
        if os.path.exists(tv_path) and os.path.getsize(tv_path) == T * 20 * 4:
            gv = torch.from_numpy(np.fromfile(tv_path, np.float32).reshape(-1, 20)[b:b + 128]).double()
            a["head_check"].append((torch.topk(lr, 20, dim=-1).values - gv).abs().amax(-1))
        del lr, lpr, prr, m, lm, dr, dm, in_r, in_r20
    del le, lpe, pe, de, in_e, in_e20
    print(f"positions {min(b + 128, T)} / {T}", file=sys.stderr, flush=True)

ranges = {"all": (0, T)}
for item in [x for x in opt["--ranges"].split(",") if x]:
    name, _, ab = item.partition(":")
    lo, _, hi = ab.partition("-")
    ranges[name] = (int(lo), min(T, int(hi)))


def q(x, p):
    return float(torch.quantile(x, p)) if x.numel() else float("nan")


out = {"T": T, "top_k": K, "top_p": P, "draws": DRAWS, "ref": opt["--ref"], "runs": {}}
for n in runs:
    a = {k: torch.cat(v) for k, v in acc[n].items() if v}
    d20 = torch.cat(r20[n])
    iv = torch.cat(inv[n])
    out["runs"][n] = {}
    for rn, (lo, hi) in ranges.items():
        o = {"positions": [lo, hi]}
        for k in ("kl", "js", "tv", "s_js", "s_tv", "mass_ref_only", "mass_run_only", "topp_mass_ref_only", "head_check"):
            if k in a:
                x = a[k][lo:hi]
                o[k] = {"mean": float(x.mean()), "p99": q(x, 0.99), "p999": q(x, 0.999), "max": float(x.max()), "argmax": lo + int(x.argmax())}
        for k in ("topk_set", "topp_set", "argmax", "sample", "sample_id"):
            o[k] = {"mean": float(a[k][lo:hi].mean()), "min": float(a[k][lo:hi].min())}
        x = d20[lo:hi].reshape(-1)
        o["r20"] = {"mean": float(x.mean()), "rms": float(x.pow(2).mean().sqrt()), "p99": q(x, 0.99), "p999": q(x, 0.999), "max": float(x.max()), "argmax": lo + int(a["r20_max"][lo:hi].argmax())}
        o["limit"] = {"mean": float(a["lim_sum"][lo:hi].sum() / a["lim_cnt"][lo:hi].sum()), "max": float(a["lim_max"][lo:hi].max()), "argmax": lo + int(a["lim_max"][lo:hi].argmax())}
        x = a["hid"][lo:hi]
        o["hidden"] = {"total": float((a["hid_num"][lo:hi].sum() / a["hid_den"][lo:hi].sum()).sqrt()), "median": float(x.median()), "p99": q(x, 0.99), "max": float(x.max()),
                       "argmax": lo + int(x.argmax()), "over_3e-3": int((x > 3e-3).sum())}
        o["live"] = {"mean": float(a["live_sum"][lo:hi].sum() / a["live_cnt"][lo:hi].sum()), "max": float(a["live_max"][lo:hi].max()), "argmax": lo + int(a["live_max"][lo:hi].argmax()),
                     "over_0.05": int((a["live_max"][lo:hi] > 0.05).sum()), "over_0.5": int((a["live_max"][lo:hi] > 0.5).sum()), "min_prob": LIVE}
        o["r20_over"] = {"0.05": int((a["r20_max"][lo:hi] > 0.05).sum()), "0.5": int((a["r20_max"][lo:hi] > 0.5).sum())}
        fl = [(lo + int(i), float(a["margin"][lo + int(i)])) for i in torch.nonzero(a["argmax"][lo:hi] == 0).reshape(-1)]
        o["flips"] = fl
        o["flips_margin_ge_0.05"] = sum(1 for _, mg in fl if mg >= 0.05)
        worst = torch.argsort(a["r20_max"][lo:hi], descending=True)[:8]
        o["worst"] = [[lo + int(i), float(a["r20_max"][lo + int(i)]), int(d20[lo + int(i)].argmax()) + 1, float(a["margin"][lo + int(i)])] for i in worst]
        g, sw = iv[lo:hi, :, 0].reshape(-1), iv[lo:hi, :, 1].reshape(-1)
        o["inversions"] = []
        for j in range(len(BUCKETS) - 1):
            mk = (g >= BUCKETS[j]) & (g < BUCKETS[j + 1])
            o["inversions"].append([BUCKETS[j], BUCKETS[j + 1] if j + 2 < len(BUCKETS) else None, int(mk.sum()), int(sw[mk].sum())])
        out["runs"][n][rn] = o
        print(f"== {n} [{rn}: {lo}..{hi - 1}]")
        print(f"  limit metric (ids in both top-20): mean {o['limit']['mean']:.5f} max {o['limit']['max']:.4f} @{o['limit']['argmax']}   top-1 {100 * o['argmax']['mean']:.3f} %  flips {[(p, round(mg, 4)) for p, mg in fl]}")
        print(f"  ref-top-20 |d|: mean {o['r20']['mean']:.5f} rms {o['r20']['rms']:.5f} p99 {o['r20']['p99']:.4f} p99.9 {o['r20']['p999']:.4f} max {o['r20']['max']:.4f} @{o['r20']['argmax']}")
        print(f"  positions with a ref-top-20 |d| > 0.05: {o['r20_over']['0.05']}, > 0.5: {o['r20_over']['0.5']}; candidates with reference probability >= {LIVE:g} only: "
              f"mean {o['live']['mean']:.5f} max {o['live']['max']:.4f} @{o['live']['argmax']}, positions > 0.05: {o['live']['over_0.05']}, > 0.5: {o['live']['over_0.5']}")
        print(f"  hidden (final residual) relative L2: all positions together {o['hidden']['total']:.2e}; per position median {o['hidden']['median']:.2e} p99 {o['hidden']['p99']:.2e} "
              f"max {o['hidden']['max']:.2e} @{o['hidden']['argmax']}, positions > 3e-3: {o['hidden']['over_3e-3']}")
        print("  worst positions (pos, |d|, ref rank, ref margin): " + "; ".join(f"{p} {e:.3f} r{rk} {mg:.2f}" for p, e, rk, mg in o["worst"]))
        print("  rank inversions by reference gap: " + "; ".join(f"[{lo_},{hi_}) {s}/{c}" for lo_, hi_, c, s in o["inversions"]))
        for k in ("kl", "js", "tv", "s_js", "s_tv"):
            print(f"  {k:5s} mean {o[k]['mean']:.3e} p99 {o[k]['p99']:.3e} p99.9 {o[k]['p999']:.3e} max {o[k]['max']:.3e} @{o[k]['argmax']}")
        print(f"  top-k set equal {100 * o['topk_set']['mean']:.2f} %; mass of candidates in one set only: ref {o['mass_ref_only']['mean']:.2e} mean / {o['mass_ref_only']['max']:.2e} max, "
              f"run {o['mass_run_only']['mean']:.2e} / {o['mass_run_only']['max']:.2e}")
        print(f"  top-p set equal {100 * o['topp_set']['mean']:.2f} %; sampling mass of reference-only candidates: mean {o['topp_mass_ref_only']['mean']:.2e} max {o['topp_mass_ref_only']['max']:.2e}")
        print(f"  sampled token equal: sorted order {100 * o['sample']['mean']:.3f} %, id order {100 * o['sample_id']['mean']:.3f} %")
        if "head_check" in o:
            print(f"  head_check (this script's head on the run's residual vs the GPU's own top-20 logits): max {o['head_check']['max']:.5f} mean {o['head_check']['mean']:.6f}")
json.dump(out, open(out_path, "w"))
