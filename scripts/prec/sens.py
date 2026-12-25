#!/usr/bin/env python3
"""Muse Glimmer precision study, task 3: which operation AMPLIFIES a small error (CPU only, float64).

  CUDA_VISIBLE_DEVICES= python3 -I sens.py <model.gguf> <ids.txt> <exact_dump_dir> <out.npz> <study_tools_dir>
        [--from 16] [--eps 1e-9] [--threads 8] [--half N]

The exact pass's residual after layer --from (L<from>.xf.f32 of the exact dump) is continued in float64 (weights = the
exact float32 Q4_K values) as the base trajectory. Perturbed trajectories start from the same residual plus Gaussian
noise of relative size --eps per position and run through the same layers, each with one part of the layer held at
the base trajectory's values, so that this part's Jacobian is removed from the propagation:
  full          nothing held: the model's own error growth
  probs         the attention probabilities (softmax of the scores) are the base's; values, gate and all else own
  values        the attention's V rows and gate are the base's; the probabilities are the trajectory's own
  ffn           the feed-forward branch's contribution is the base's
  attn          the whole attention branch's contribution is the base's
  half          as full, but the noise is put on the positions < --half only (default T / 2): what reaches the
                later positions travels through the attention
Per trajectory, layer and position: |x' - x| / |x| after the attention branch (xa) and after the layer (xf).
The amplification of a position is that ratio divided by eps (the trajectories are linear in eps as long as it is
small: float64 rounding is 1e-16).
"""
import math
import os
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import torch

args = sys.argv[1:]
path, ids_path, ex_dir, out_path, tools_dir = args[:5]
opt = {"--from": "16", "--eps": "1e-9", "--threads": "8", "--half": "0", "--variants": "full,probs,values,ffn,attn,half"}
for i, a in enumerate(args):
    if a in opt:
        opt[a] = args[i + 1]
sys.path.insert(0, tools_dir)
import torch_ref as R  # noqa: E402
from gguf import GGUFReader  # noqa: E402

N_LAYER, D, N_HEAD, N_KV, HD, WINDOW = R.N_LAYER, R.D, R.N_HEAD, R.N_KV, R.HD, R.WINDOW
EPS, POST_EPS = R.EPS, R.POST_EPS
torch.set_num_threads(int(opt["--threads"]))
torch.set_grad_enabled(False)
torch.set_default_dtype(torch.float64)
L0 = int(opt["--from"])
eps = float(opt["--eps"])
ids = [int(v) for v in open(ids_path).read().split()]
T = len(ids)
half = int(opt["--half"]) or T // 2
r = GGUFReader(path, "r")
ts = {t.name: t for t in r.tensors}
VAR = opt["--variants"].split(",")
x0 = torch.from_numpy(np.fromfile(os.path.join(ex_dir, f"L{L0}.xf.f32"), np.float32).reshape(T, D)).double()
gen = torch.Generator().manual_seed(20261225)
noise = torch.randn((T, D), generator=gen, dtype=torch.float64)
noise = noise / noise.pow(2).sum(-1, keepdim=True).sqrt() * x0.pow(2).sum(-1, keepdim=True).sqrt() * eps
X = {"base": x0}
for v in VAR:
    n = noise.clone()
    if v == "half":
        n[half:] = 0
    X[v] = x0 + n
pos = torch.arange(T)
delta = pos[:, None] - pos[None, :]
mask_full = torch.where(delta >= 0, 0.0, float("-inf"))
mask_swa = torch.where((delta >= 0) & (delta < WINDOW), 0.0, float("-inf"))
scale = 1.0 / math.sqrt(HD)
rep = N_HEAD // N_KV
inv = 1.0 / (R.ROPE_BASE ** (torch.arange(0, HD, 2, dtype=torch.float64) / HD))
ang = pos.double()[:, None] * inv[None, :]
COS, SIN = ang.cos()[:, None, :], ang.sin()[:, None, :]


def rope(x):
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * COS - x2 * SIN, x1 * SIN + x2 * COS], dim=-1).flatten(-2)


def rms(x, e):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + e)


def rel(a, b):
    return ((a - b).pow(2).sum(-1) / b.pow(2).sum(-1)).sqrt().numpy()


res = {v: {"xa": np.zeros((N_LAYER, T)), "xf": np.zeros((N_LAYER, T))} for v in VAR}
t0 = time.time()
for il in range(L0 + 1, N_LAYER):
    p = f"blk.{il}."
    is_swa = (il % 4) != 3
    W = {n: R.dequant_q4k(ts[p + n + ".weight"]).T.contiguous().double() for n in ("attn_q", "attn_k", "attn_v", "attn_gate", "attn_output", "ffn_gate", "ffn_up", "ffn_down")}
    G = {n: R.f32(ts[p + n + ".weight"]).double() for n in ("attn_norm", "attn_q_norm", "attn_k_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm")}
    mask = mask_swa if is_swa else mask_full
    names = ["base"] + VAR
    Q, K, V, GT = {}, {}, {}, {}
    for n in names:
        h = rms(X[n], EPS) * G["attn_norm"]
        q = rms((h @ W["attn_q"]).view(T, N_HEAD, HD), EPS) * G["attn_q_norm"]
        k = rms((h @ W["attn_k"]).view(T, N_KV, HD), EPS) * G["attn_k_norm"]
        if is_swa:
            q, k = rope(q), rope(k)
        Q[n], K[n], V[n], GT[n] = q, k, (h @ W["attn_v"]).view(T, N_KV, HD), torch.sigmoid(h @ W["attn_gate"])
    A = {n: torch.empty((T, N_HEAD, HD)) for n in names}
    for kvh in range(N_KV):
        sl = slice(kvh * rep, (kvh + 1) * rep)
        pb = torch.softmax(torch.matmul(Q["base"][:, sl].permute(1, 0, 2), K["base"][:, kvh].T) * scale + mask, dim=-1)
        A["base"][:, sl] = torch.matmul(pb, V["base"][:, kvh]).permute(1, 0, 2)
        for n in VAR:
            if n == "attn":
                continue
            if n == "probs":
                A[n][:, sl] = torch.matmul(pb, V[n][:, kvh]).permute(1, 0, 2)
                continue
            pv = torch.softmax(torch.matmul(Q[n][:, sl].permute(1, 0, 2), K[n][:, kvh].T) * scale + mask, dim=-1)
            A[n][:, sl] = torch.matmul(pv, (V["base"] if n == "values" else V[n])[:, kvh]).permute(1, 0, 2)
            del pv
        del pb
    BR = {}
    for n in names:
        if n == "attn":
            continue
        a = A[n].reshape(T, N_HEAD * HD) * (GT["base"] if n == "values" else GT[n])
        BR[n] = rms(a @ W["attn_output"], POST_EPS) * G["post_attention_norm"]
    XA = {n: X[n] + (BR["base"] if n == "attn" else BR[n]) for n in names}
    del Q, K, V, GT, A, BR
    F = {}
    for n in names:
        if n == "ffn":
            continue
        h = rms(XA[n], EPS) * G["ffn_norm"]
        g = torch.nn.functional.silu(h @ W["ffn_gate"]) * (h @ W["ffn_up"])
        F[n] = rms(g @ W["ffn_down"], POST_EPS) * G["post_ffw_norm"]
        del g
    X = {n: XA[n] + (F["base"] if n == "ffn" else F[n]) for n in names}
    for n in VAR:
        res[n]["xa"][il] = rel(XA[n], XA["base"])
        res[n]["xf"][il] = rel(X[n], X["base"])
    del W, XA, F
    line = f"layer {il} ({'local' if is_swa else 'global'}) t={time.time() - t0:.0f}s  gain median/p99/max: "
    for n in VAR:
        g = res[n]["xf"][il] / eps
        line += f"{n} {np.median(g):.2f}/{np.quantile(g, 0.99):.1f}/{g.max():.0f}@{int(g.argmax())}  "
    print(line, flush=True)
    np.savez_compressed(out_path, eps=eps, start=L0, half=half, variants=np.array(VAR), **{f"{n}_{pt}": res[n][pt] for n in VAR for pt in ("xa", "xf")})
print("done")
