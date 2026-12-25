#!/usr/bin/env python3
"""Muse Glimmer precision study, task 3: what one exact layer does to an inherited error, part by part (CPU, float64).

  CUDA_VISIBLE_DEVICES= python3 -I amp1.py <model.gguf> <ids.txt> <exact_dump_dir> <gpu_dump_dir> <study_tools_dir> <out.json>
        --layers 19,20,21,23 --positions 872,964,... [--threads 8]

For a layer l: the exact layer (float64, exact Q4_K weights) is applied to the exact pass's residual x (L<l-1>.xf of
the exact dump) and to the GPU pass's residual x' = x + e (same file of the GPU dump). No new rounding is involved:
the difference of the two outputs is purely what the layer's own function does to the inherited error e.
  in        |e| / |x|                                   inherited relative error at the layer's input
  att       relative difference of the gated attention output
  xa, xf    relative difference of the residual after the attention branch / after the layer; gain = xf / in
Hybrids (all computed from x' except the named part, which is taken from the x computation), relative difference of xa:
  no_probs  attention probabilities from x        (what remains without the softmax path)
  only_probs  everything from x except the probabilities from x'   (the softmax path alone)
  no_v      V rows from x          no_gate  gate from x
Per position also: for the head with the largest change of its output, the attention entropy, the largest weights
(position: weight in x -> weight in x'), the score spread and the largest score change.
"""
import json
import math
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import torch

args = sys.argv[1:]
path, ids_path, ex_dir, gpu_dir, tools_dir, out_path = args[:6]
opt = {"--layers": "19", "--positions": "1882", "--threads": "8"}
for i, a in enumerate(args):
    if a in opt:
        opt[a] = args[i + 1]
sys.path.insert(0, tools_dir)
import torch_ref as R  # noqa: E402
from gguf import GGUFReader  # noqa: E402

N_HEAD, N_KV, HD, WINDOW, D = R.N_HEAD, R.N_KV, R.HD, R.WINDOW, R.D
EPS, POST_EPS = R.EPS, R.POST_EPS
torch.set_num_threads(int(opt["--threads"]))
torch.set_grad_enabled(False)
torch.set_default_dtype(torch.float64)
POS = [int(v) for v in opt["--positions"].split(",")]
ids = [int(v) for v in open(ids_path).read().split()]
T = len(ids)
r = GGUFReader(path, "r")
ts = {t.name: t for t in r.tensors}
pos = torch.arange(T)
inv = 1.0 / (R.ROPE_BASE ** (torch.arange(0, HD, 2, dtype=torch.float64) / HD))
ang = pos.double()[:, None] * inv[None, :]
COS, SIN = ang.cos()[:, None, :], ang.sin()[:, None, :]
scale = 1.0 / math.sqrt(HD)
rep = N_HEAD // N_KV


def rope(x):
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * COS - x2 * SIN, x1 * SIN + x2 * COS], dim=-1).flatten(-2)


def rms(x, e):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + e)


def rel(a, b):
    return ((a - b).pow(2).sum(-1) / b.pow(2).sum(-1).clamp_min(1e-300)).sqrt()


out = {"positions": POS, "layers": {}}
for il in [int(v) for v in opt["--layers"].split(",")]:
    p = f"blk.{il}."
    is_swa = (il % 4) != 3
    W = {n: R.dequant_q4k(ts[p + n + ".weight"]).T.contiguous().double() for n in ("attn_q", "attn_k", "attn_v", "attn_gate", "attn_output", "ffn_gate", "ffn_up", "ffn_down")}
    G = {n: R.f32(ts[p + n + ".weight"]).double() for n in ("attn_norm", "attn_q_norm", "attn_k_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm")}
    xs = {"x": torch.from_numpy(np.fromfile(os.path.join(ex_dir, f"L{il - 1}.xf.f32"), np.float32).reshape(T, D)).double(),
          "g": torch.from_numpy(np.fromfile(os.path.join(gpu_dir, f"L{il - 1}.xf.f32"), np.float32).reshape(T, D)).double()}
    Q, K, V, GT = {}, {}, {}, {}
    for n, x in xs.items():
        h = rms(x, EPS) * G["attn_norm"]
        q = rms((h @ W["attn_q"]).view(T, N_HEAD, HD), EPS) * G["attn_q_norm"]
        k = rms((h @ W["attn_k"]).view(T, N_KV, HD), EPS) * G["attn_k_norm"]
        if is_swa:
            q, k = rope(q), rope(k)
        Q[n], K[n], V[n], GT[n] = q, k, (h @ W["attn_v"]).view(T, N_KV, HD), torch.sigmoid(h @ W["attn_gate"]).view(T, N_HEAD, HD)
    # attention only for the query rows of interest (all key rows)
    rows = torch.tensor(POS)
    delta = rows[:, None] - pos[None, :]
    ok = (delta >= 0) & (delta < WINDOW) if is_swa else delta >= 0
    mask = torch.where(ok, 0.0, float("-inf"))
    S, PR = {}, {}
    for n in xs:
        s = torch.empty((len(POS), N_HEAD, T))
        for kvh in range(N_KV):
            s[:, kvh * rep:(kvh + 1) * rep] = torch.einsum("phd,td->pht", Q[n][rows, kvh * rep:(kvh + 1) * rep], K[n][:, kvh]) * scale
        S[n] = s + mask[:, None, :]
        PR[n] = torch.softmax(S[n], dim=-1)

    def att(pn, vn, gn):
        a = torch.empty((len(POS), N_HEAD, HD))
        for kvh in range(N_KV):
            a[:, kvh * rep:(kvh + 1) * rep] = torch.einsum("pht,td->phd", PR[pn][:, kvh * rep:(kvh + 1) * rep], V[vn][:, kvh])
        return a * GT[gn][rows]

    def xa_of(a, xn):
        return xs[xn][rows] + rms(a.reshape(len(POS), -1) @ W["attn_output"], POST_EPS) * G["post_attention_norm"]

    def xf_of(xa):
        h = rms(xa, EPS) * G["ffn_norm"]
        g = torch.nn.functional.silu(h @ W["ffn_gate"]) * (h @ W["ffn_up"])
        return xa + rms(g @ W["ffn_down"], POST_EPS) * G["post_ffw_norm"]

    a_x, a_g = att("x", "x", "x"), att("g", "g", "g")
    xa_x, xa_g = xa_of(a_x, "x"), xa_of(a_g, "g")
    xf_x, xf_g = xf_of(xa_x), xf_of(xa_g)
    hyb = {"no_probs": xa_of(att("x", "g", "g"), "g"), "no_v": xa_of(att("g", "x", "g"), "g"), "no_gate": xa_of(att("g", "g", "x"), "g")}
    only_probs = xa_of(att("g", "x", "x"), "x")
    e_in = rel(xs["g"][rows], xs["x"][rows])
    rec = {"kind": "local" if is_swa else "global", "in": e_in.tolist(), "att": rel(a_g.reshape(len(POS), -1), a_x.reshape(len(POS), -1)).tolist(), "xa": rel(xa_g, xa_x).tolist(),
           "xf": rel(xf_g, xf_x).tolist(), "only_probs": rel(only_probs, xa_x).tolist(), "ffn_gain": (rel(xf_g, xf_x) / rel(xa_g, xa_x)).tolist()}
    for n, v in hyb.items():
        rec[n] = rel(v, xa_x).tolist()
    # all-position context: the same input error elsewhere
    e_all = rel(xs["g"], xs["x"])
    rec["in_all_median"] = float(e_all.median())
    rec["heads"] = []
    for i, pq in enumerate(POS):
        dh = (a_g[i] - a_x[i]).pow(2).sum(-1).sqrt() / a_x[i].pow(2).sum(-1).sqrt().clamp_min(1e-300)       # per head relative change
        dabs = (a_g[i] - a_x[i]).pow(2).sum(-1).sqrt()
        hbest = int(dabs.argmax())
        px, pg = PR["x"][i, hbest], PR["g"][i, hbest]
        sx, sg = S["x"][i, hbest], S["g"][i, hbest]
        fin = torch.isfinite(sx)
        top = torch.topk(px, 5).indices.tolist()
        ent = float(-(px[px > 0] * px[px > 0].log()).sum())
        ds = (sg - sx)[fin]
        rec["heads"].append({"pos": pq, "head": hbest, "head_rel_change": float(dh[hbest]), "share_of_att_change": float(dabs[hbest] ** 2 / dabs.pow(2).sum()), "entropy": ent,
                             "top": [[t, float(px[t]), float(pg[t]), float(sx[t]), float(sg[t] - sx[t])] for t in top], "score_std": float(sx[fin].std()), "score_max": float(sx[fin].max()),
                             "dscore_rms": float(ds.pow(2).mean().sqrt()), "dscore_max": float(ds.abs().max()), "tv_probs": float(0.5 * (px - pg).abs().sum()),
                             "tv_all_heads_max": float((0.5 * (PR["x"][i] - PR["g"][i]).abs().sum(-1)).max()), "q_rel": float(rel(Q["g"][pq, hbest], Q["x"][pq, hbest])),
                             "qnorm": float(Q["x"][pq, hbest].pow(2).sum().sqrt()), "knorm_top": float(K["x"][top[0], hbest // rep].pow(2).sum().sqrt())})
    out["layers"][il] = rec
    print(f"layer {il} ({rec['kind']}): input error all-position median {rec['in_all_median']:.2e}")
    for i, pq in enumerate(POS):
        hd = rec["heads"][i]
        print(f"  pos {pq}: in {rec['in'][i]:.2e} -> att {rec['att'][i]:.2e} xa {rec['xa'][i]:.2e} xf {rec['xf'][i]:.2e} (gain {rec['xf'][i] / rec['in'][i]:.2f}) | xa with: no_probs {rec['no_probs'][i]:.2e} only_probs {rec['only_probs'][i]:.2e} "
              f"no_v {rec['no_v'][i]:.2e} no_gate {rec['no_gate'][i]:.2e} | head {hd['head']} (share {hd['share_of_att_change']:.2f}) entropy {hd['entropy']:.2f} TV {hd['tv_probs']:.1e} dscore rms {hd['dscore_rms']:.1e} max {hd['dscore_max']:.1e} "
              f"score max {hd['score_max']:.1f} std {hd['score_std']:.1f} |q| {hd['qnorm']:.1f} |k| {hd['knorm_top']:.1f} top " + " ".join(f"{t}:{a:.3f}->{b:.3f}" for t, a, b, _, _ in hd["top"][:3]), flush=True)
    del W, Q, K, V, GT, S, PR
    json.dump(out, open(out_path, "w"))
