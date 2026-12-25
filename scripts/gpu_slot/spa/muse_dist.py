#!/usr/bin/env python3
"""Muse Glimmer: sampling-distribution metrics of GPU runs against the exact pass, per position (CPU only).

  CUDA_VISIBLE_DEVICES= python3 -I muse_dist.py <model.gguf> <exact_dump_dir> <study_tools_dir> <out.json> NAME=<gpu_dump_dir> [...]
        [--threads 16] [--positions 872,...] [--draws 32]

The logits of a run are its final residual (L51.xf of its dump) through the exact float32 output norm and output
matrix: the head's own arithmetic on the GPU is NOT in these numbers; the difference to the GPU's own top-20 logits
(top_vals.f32 of the dump) is printed as a check. Official sampling: temperature 1.0, top_k 64, then top_p 0.95 (the
smallest set of the most probable tokens whose probability reaches 0.95, renormalised).
Per position, run against exact:
  full distribution (softmax over the vocabulary): KL(exact || run), Jensen-Shannon divergence, total variation
  sampling distribution (after top_k and top_p):   Jensen-Shannon, total variation; KL where the candidate sets agree
  top-k candidate set equal; candidate set after top-p equal; argmax equal
  sampled token equal with the SAME uniform random numbers (--draws numbers per position, fixed seed): "sample" =
  inverse CDF over the candidates in descending probability (a sampler that sorts; two nearly equal candidates that
  swap places then give other tokens), "sample_id" = inverse CDF over the candidates in token-id order
These metrics are additional; the fixed acceptance limits on logits are not replaced by them.
"""
import json
import math
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import torch

args = sys.argv[1:]
path, ex_dir, tools_dir, out_path = args[:4]
runs = dict(a.split("=", 1) for a in args[4:] if "=" in a and not a.startswith("--"))
opt = {"--threads": "16", "--positions": "872,964,1856,1882,2078,2420,2441,1021,1883", "--draws": "32"}
for i, a in enumerate(args):
    if a in opt:
        opt[a] = args[i + 1]
sys.path.insert(0, tools_dir)
import torch_ref as R  # noqa: E402
from gguf import GGUFReader  # noqa: E402

POS = [int(x) for x in opt["--positions"].split(",")]
K, P, DRAWS = 64, 0.95, int(opt["--draws"])
torch.set_num_threads(int(opt["--threads"]))
torch.set_grad_enabled(False)
r = GGUFReader(path, "r")
ts = {t.name: t for t in r.tensors}
logit_scale = float(r.fields["muse-glimmer.logit_scale"].parts[-1][0])
softcap = float(r.fields["muse-glimmer.final_logit_softcapping"].parts[-1][0])
w_out = R.dequant_q4k(ts["output.weight"]).T.contiguous()
g_out = R.f32(ts["output_norm.weight"])


def final(d):
    return torch.from_numpy(np.fromfile(os.path.join(d, "L51.xf.f32"), np.float32).reshape(-1, R.D))


def head(x):
    return (torch.tanh(((R.rms(x, R.EPS) * g_out) @ w_out) * logit_scale / softcap) * softcap).double()


def sampling(lg):
    """candidates in descending probability after top_k and top_p: ids [T][K], probabilities [T][K] (0 beyond the set), set size"""
    val, idx = torch.topk(lg, K, dim=-1)
    pr = torch.softmax(val, dim=-1)
    cum = pr.cumsum(-1)
    keep = (cum - pr) < P            # a token is kept while the probability before it is below top_p
    pr = pr * keep
    return idx, pr / pr.sum(-1, keepdim=True), keep.sum(-1)


xe = final(ex_dir)
T = xe.shape[0]
xr = {n: final(d) for n, d in runs.items()}
gen = torch.Generator().manual_seed(20261225)
U = torch.rand((T, DRAWS), generator=gen, dtype=torch.float64)
acc = {n: {k: [] for k in ("kl", "js", "tv", "s_js", "s_tv", "s_kl", "topk_set", "topp_set", "argmax", "sample", "sample_id", "head_check")} for n in runs}
for b in range(0, T, 128):
    le = head(xe[b:b + 128])
    lpe = torch.log_softmax(le, -1)
    pe = lpe.exp()
    ie, se, ne = sampling(le)
    tok_e = torch.gather(ie, 1, torch.searchsorted(se.cumsum(-1).contiguous(), U[b:b + 128].contiguous()).clamp_max(K - 1))
    for n in runs:
        lr = head(xr[n][b:b + 128])
        lpr = torch.log_softmax(lr, -1)
        prr = lpr.exp()
        m = 0.5 * (pe + prr)
        lm = m.log()
        a = acc[n]
        a["kl"].append((pe * (lpe - lpr)).sum(-1))
        a["js"].append(0.5 * (pe * (lpe - lm)).sum(-1) + 0.5 * (prr * (lpr - lm)).sum(-1))
        a["tv"].append(0.5 * (pe - prr).abs().sum(-1))
        ir, sr, nr = sampling(lr)
        # sampling distributions on the vocabulary (sparse: scatter the K candidates)
        de = torch.zeros_like(le).scatter_(1, ie, se)
        dr = torch.zeros_like(le).scatter_(1, ir, sr)
        dm = 0.5 * (de + dr)
        def xlogy(p, q):
            return torch.where(p > 0, p * (p.clamp_min(1e-300).log() - q.clamp_min(1e-300).log()), torch.zeros_like(p)).sum(-1)
        a["s_js"].append(0.5 * xlogy(de, dm) + 0.5 * xlogy(dr, dm))
        a["s_tv"].append(0.5 * (de - dr).abs().sum(-1))
        same_p = ((de > 0) == (dr > 0)).all(-1)
        a["s_kl"].append(torch.where(same_p, xlogy(de, dr), torch.full_like(same_p, float("nan"), dtype=torch.float64)))
        a["topk_set"].append((torch.sort(ie, -1).values == torch.sort(ir, -1).values).all(-1).double())
        a["topp_set"].append(same_p.double())
        a["argmax"].append((ie[:, 0] == ir[:, 0]).double())
        tok_r = torch.gather(ir, 1, torch.searchsorted(sr.cumsum(-1).contiguous(), U[b:b + 128].contiguous()).clamp_max(K - 1))
        a["sample"].append((tok_e == tok_r).double().mean(-1))
        # the same numbers with the candidates in token-id order (an order that does not depend on the run)
        tid_e = torch.searchsorted(de.cumsum(-1).contiguous(), U[b:b + 128].contiguous()).clamp_max(de.shape[1] - 1)
        tid_r = torch.searchsorted(dr.cumsum(-1).contiguous(), U[b:b + 128].contiguous()).clamp_max(dr.shape[1] - 1)
        a["sample_id"].append((tid_e == tid_r).double().mean(-1))
        tv_path = os.path.join(runs[n], "top_vals.f32")
        if os.path.exists(tv_path) and os.path.getsize(tv_path) == T * 20 * 4:
            gv = torch.from_numpy(np.fromfile(tv_path, np.float32).reshape(-1, 20)[b:b + 128]).double()
            a["head_check"].append((torch.topk(lr, 20, dim=-1).values - gv).abs().amax(-1))
        del lr, lpr, prr, m, lm, de, dr, dm
    del le, lpe, pe
    print(f"positions {min(b + 128, T)} / {T}", file=sys.stderr, flush=True)

out = {"T": T, "positions": POS, "top_k": K, "top_p": P, "draws": DRAWS, "runs": {}}
for n, a in acc.items():
    o = {}
    for k, v in a.items():
        if not v:
            continue
        x = torch.cat(v)
        ok = x[~torch.isnan(x)]
        o[k] = {"mean": float(ok.mean()), "p99": float(torch.quantile(ok, 0.99)), "max": float(ok.max()), "min": float(ok.min()), "argmax_pos": int(torch.nan_to_num(x, nan=-1.0).argmax()),
                "n": int(ok.numel()), "at_positions": [float(x[p]) for p in POS]}
    out["runs"][n] = o
    print(f"== {n}")
    for k in ("kl", "js", "tv", "s_js", "s_tv", "s_kl"):
        print(f"  {k:6s} mean {o[k]['mean']:.3e}  p99 {o[k]['p99']:.3e}  max {o[k]['max']:.3e} @{o[k]['argmax_pos']}  (positions counted {o[k]['n']})")
    for k in ("topk_set", "topp_set", "argmax", "sample", "sample_id"):
        print(f"  {k:8s} agreement {100 * o[k]['mean']:.4f} %  (worst position value {o[k]['min']:.4f})")
    if "head_check" in o:
        print(f"  check: exact head on the run's final residual against the GPU's own top-20 logits: max {o['head_check']['max']:.5f}, mean {o['head_check']['mean']:.6f}")
json.dump(out, open(out_path, "w"))
