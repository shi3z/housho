#!/usr/bin/env python3
"""Muse Glimmer, where the logit error of a GPU configuration arises and what amplifies it (CPU only).

Inputs: the exact pass's dumps (reference B, muse_diag_factors.py --dump: L<k>.{k,v,att,xa,xf}.f32) and the dumps of
one GPU run (tests/muse_diag_dump --dump, the same files). Diagnostic only; derived from scripts/muse_diag_factors.py.

  CUDA_VISIBLE_DEVICES= python3 -I muse_trace.py <model.gguf> <ids.txt> <exact_dump_dir> <gpu_dump_dir> <out_dir>
        <study_tools_dir> [--threads 16] [--positions 872,964,...] [--states full|min] [--layers N]

Per layer, with the layer's weights dequantised once:
 1. CHAINED error: the GPU dump against the exact dump at the five dumped points
      k    K rows as stored before the float16 cast   (input RMSNorm, K projection, K norm, RoPE in sliding layers)
      v    V rows before the cast                      (input RMSNorm, V projection)
      att  gated attention output                      (Q projection, Q norm, RoPE, scores, softmax, PV, gate)
      xa   residual after the attention branch         (output projection, post-attention RMSNorm, addition)
      xf   residual after the feed-forward branch      (RMSNorm, gate/up projections, SiLU, down projection, norm, addition)
 2. LOCAL error (teacher forcing): the exact float32 layer is applied to the GPU's OWN input of that operation and
    compared with the GPU's output, so that nothing inherited from earlier layers is counted:
      e_k   = k_gpu  - K(x_gpu[l-1])                 e_v = v_gpu - V(x_gpu[l-1])
      e_att = att_gpu - Attn(Q(x_gpu[l-1]), float16(k_gpu), float16(v_gpu))     (Q / gate projections + attention kernel)
      store = Attn(.., float16(k_gpu), float16(v_gpu)) - Attn(.., k_gpu, v_gpu)   (what the float16 K/V cast does here)
      e_xa  = xa_gpu - Out(x_gpu[l-1], att_gpu)      e_xf = xf_gpu - Ffn(xa_gpu)
    Statistics per point: max abs error, RMSE, relative L2 error, cosine similarity; over all positions and at the
    listed positions.
 3. CONTRIBUTION by exact propagation: states that start as the exact pass and receive the measured local errors of
    chosen operations / layers only (K: e_k, V: e_v, S: float16 cast of K/V, A: e_att, O: e_xa, F: e_xf):
      all                      every error in every layer (emulates the GPU run; compared with the GPU's own logits)
      only_X, but_X            one operation class in every layer / every class except one (= that operation replaced
                               by the reference)
      grp_a_b                  every class, layers a..b only
    For every state: the logits at the exact pass's top-20 ids of every position against the exact logits.
Output: <out_dir>/trace.json (all statistics), stdout: progress per layer.
"""
import json
import math
import os
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import torch

args = sys.argv[1:]
path, ids_path, ex_dir, gpu_dir, out_dir, tools_dir = args[:6]
opt = {"--threads": "16", "--positions": "872,964,1856,1882,2078,2420,2441,1021,1883", "--states": "full", "--layers": "52"}
for i, a in enumerate(args):
    if a in opt:
        opt[a] = args[i + 1]
sys.path.insert(0, tools_dir)
import torch_ref as R  # noqa: E402
from gguf import GGUFReader  # noqa: E402

N_LAYER, D, N_HEAD, N_KV, HD, WINDOW = R.N_LAYER, R.D, R.N_HEAD, R.N_KV, R.HD, R.WINDOW
EPS, POST_EPS = R.EPS, R.POST_EPS
POS = [int(x) for x in opt["--positions"].split(",")]
NL = int(opt["--layers"])


def h16(x):
    return x.half().float()


def load(d, il, name, w):
    return torch.from_numpy(np.fromfile(os.path.join(d, f"L{il}.{name}.f32"), np.float32).reshape(-1, w))


def stats(a, b, rows=None):
    """a against b (reference): max abs, RMSE, relative L2, cosine; over all rows or the given rows"""
    if rows is not None:
        a, b = a[rows], b[rows]
    a, b = a.double().reshape(a.shape[0], -1), b.double().reshape(b.shape[0], -1)
    d = a - b
    return [float(d.abs().max()), float(d.pow(2).mean().sqrt()), float(d.pow(2).sum().sqrt() / b.pow(2).sum().sqrt().clamp_min(1e-300)),
            float((a * b).sum() / (a.pow(2).sum().sqrt() * b.pow(2).sum().sqrt()).clamp_min(1e-300))]


def rel_rows(a, b):
    a, b = a.double().reshape(a.shape[0], -1), b.double().reshape(b.shape[0], -1)
    return ((a - b).pow(2).sum(-1) / b.pow(2).sum(-1).clamp_min(1e-300)).sqrt()


def main():
    torch.set_num_threads(int(opt["--threads"]))
    torch.set_grad_enabled(False)
    os.makedirs(out_dir, exist_ok=True)
    ids = [int(v) for v in open(ids_path).read().split()]
    T = len(ids)
    r = GGUFReader(path, "r")
    ts = {t.name: t for t in r.tensors}
    logit_scale = float(r.fields["muse-glimmer.logit_scale"].parts[-1][0])
    softcap = float(r.fields["muse-glimmer.final_logit_softcapping"].parts[-1][0])
    t0 = time.time()
    te = ts["token_embd.weight"]
    raw = np.asarray(te.data).reshape(202048, -1)

    class Rows:
        def __init__(self, data, shape):
            self.data, self.shape = data, shape
    uniq = sorted(set(ids))
    emb = R.dequant_q4k(Rows(np.ascontiguousarray(raw[uniq]), (D, len(uniq))))
    x0 = R.rms(emb[[uniq.index(i) for i in ids]], EPS)

    pos = torch.arange(T)
    delta = pos[:, None] - pos[None, :]
    mask_full = torch.where(delta >= 0, 0.0, float("-inf"))
    mask_swa = torch.where((delta >= 0) & (delta < WINDOW), 0.0, float("-inf"))
    scale = 1.0 / math.sqrt(HD)
    rep = N_HEAD // N_KV

    # states: name -> function(layer) -> set of operation classes whose measured local error is applied
    ALL = set("KVSAOF")
    states = {"all": lambda l: ALL}
    if opt["--states"] == "full":
        for c in "KVSAOF":
            states["only_" + c] = (lambda l, c=c: {c})
            states["but_" + c] = (lambda l, c=c: ALL - {c})
        for a in range(0, N_LAYER, 4):
            states[f"grp_{a}_{a + 3}"] = (lambda l, a=a: ALL if a <= l <= a + 3 else set())
    else:
        for c in "SA":
            states["only_" + c] = (lambda l, c=c: {c})
            states["but_" + c] = (lambda l, c=c: ALL - {c})
        states["only_lin"] = lambda l: set("KVOF")
    xs = {n: None for n in states}      # None: still equal to the exact pass
    out = {"T": T, "positions": POS, "layers": [], "states": list(states)}
    xg_prev, xe_prev = x0, x0

    def attn(q, k, v, is_swa):
        a = torch.empty((T, N_HEAD, HD))
        mask = mask_swa if is_swa else mask_full
        for kvh in range(N_KV):
            att = torch.matmul(q[:, kvh * rep:(kvh + 1) * rep].permute(1, 0, 2), k[:, kvh].T) * scale
            att = torch.softmax(att + mask, dim=-1)
            a[:, kvh * rep:(kvh + 1) * rep] = torch.matmul(att, v[:, kvh]).permute(1, 0, 2)
            del att
        return a.reshape(T, N_HEAD * HD)

    for il in range(NL):
        p = f"blk.{il}."
        is_swa = (il % 4) != 3
        W = {n: R.dequant_q4k(ts[p + n + ".weight"]).T.contiguous() for n in ("attn_q", "attn_k", "attn_v", "attn_gate", "attn_output", "ffn_gate", "ffn_up", "ffn_down")}
        G = {n: R.f32(ts[p + n + ".weight"]) for n in ("attn_norm", "attn_q_norm", "attn_k_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm")}

        def qkv(x):
            h = R.rms(x, EPS) * G["attn_norm"]
            q = R.rms((h @ W["attn_q"]).view(T, N_HEAD, HD), EPS) * G["attn_q_norm"]
            k = R.rms((h @ W["attn_k"]).view(T, N_KV, HD), EPS) * G["attn_k_norm"]
            v = (h @ W["attn_v"]).view(T, N_KV, HD)
            if is_swa:
                q, k = R.rope_interleaved(q, pos), R.rope_interleaved(k, pos)
            return q, k, v, torch.sigmoid(h @ W["attn_gate"])

        def out_branch(x, a):
            return x + R.rms(a @ W["attn_output"], POST_EPS) * G["post_attention_norm"]

        def ffn_branch(xa):
            h = R.rms(xa, EPS) * G["ffn_norm"]
            g = torch.nn.functional.silu(h @ W["ffn_gate"]) * (h @ W["ffn_up"])
            return xa + R.rms(g @ W["ffn_down"], POST_EPS) * G["post_ffw_norm"]

        E = {n: load(ex_dir, il, n, w) for n, w in (("k", N_KV * HD), ("v", N_KV * HD), ("att", N_HEAD * HD), ("xa", D), ("xf", D))}
        Gd = {n: load(gpu_dir, il, n, w) for n, w in (("k", N_KV * HD), ("v", N_KV * HD), ("att", N_HEAD * HD), ("xa", D), ("xf", D))}
        rec = {"layer": il, "kind": "local" if is_swa else "global", "chained": {}, "local": {}, "chained_pos": {}, "local_pos": {}}
        for n in ("k", "v", "att", "xa", "xf"):
            rec["chained"][n] = stats(Gd[n], E[n])
            rec["chained_pos"][n] = [float(z) for z in rel_rows(Gd[n], E[n])[POS]]
        # local errors on the GPU's own inputs
        q, kL, vL, gate = qkv(xg_prev)
        gk, gv = Gd["k"].view(T, N_KV, HD), Gd["v"].view(T, N_KV, HD)
        e_k, e_v = gk - kL, gv - vL
        att16 = attn(q, h16(gk), h16(gv), is_swa) * gate
        att32 = attn(q, gk, gv, is_swa) * gate
        e_att = Gd["att"] - att16
        xaL = out_branch(xg_prev, Gd["att"])
        e_xa = Gd["xa"] - xaL
        xfL = ffn_branch(Gd["xa"])
        e_xf = Gd["xf"] - xfL
        loc = {"k": (gk, kL), "v": (gv, vL), "att": (Gd["att"], att16), "store": (att16, att32), "xa": (Gd["xa"], xaL), "xf": (Gd["xf"], xfL)}
        for n, (a, b) in loc.items():
            rec["local"][n] = stats(a, b)
            rec["local_pos"][n] = [float(z) for z in rel_rows(a, b)[POS]]
        del q, kL, vL, gate, att16, att32, xaL, xfL
        # states
        rec["state_rel_xf"] = {}
        for name, fl in states.items():
            f = fl(il)
            if xs[name] is None and not f:
                continue                    # still the exact pass
            x = xs[name] if xs[name] is not None else xe_prev
            q, k, v, gate = qkv(x)
            if "K" in f:
                k = k + e_k
            if "V" in f:
                v = v + e_v
            if "S" in f:
                k, v = h16(k), h16(v)
            a = attn(q, k, v, is_swa) * gate
            if "A" in f:
                a = a + e_att
            xa = out_branch(x, a)
            if "O" in f:
                xa = xa + e_xa
            xf = ffn_branch(xa)
            if "F" in f:
                xf = xf + e_xf
            xs[name] = xf
            rr = rel_rows(xf, E["xf"])
            rec["state_rel_xf"][name] = [float(rr.pow(2).mean().sqrt()), float(rr.max()), int(rr.argmax())] + [float(z) for z in rr[POS]]
            del q, k, v, gate, a, xa
        rr = rel_rows(Gd["xf"], E["xf"])
        rec["gpu_rel_xf"] = [float(rr.pow(2).mean().sqrt()), float(rr.max()), int(rr.argmax())] + [float(z) for z in rr[POS]]
        out["layers"].append(rec)
        xg_prev, xe_prev = Gd["xf"], E["xf"]
        del W, E, Gd, e_k, e_v, e_att, e_xa, e_xf
        json.dump(out, open(os.path.join(out_dir, "trace.partial.json"), "w"))
        ra = rec["state_rel_xf"].get("all", [0, 0, 0])
        print(f"layer {il} ({rec['kind']}) t={time.time() - t0:.0f}s  gpu rel xf rms/max {rec['gpu_rel_xf'][0]:.2e}/{rec['gpu_rel_xf'][1]:.2e}@{rec['gpu_rel_xf'][2]}  emulated {ra[0]:.2e}/{ra[1]:.2e}"
              f"  local rel: k {rec['local']['k'][2]:.1e} v {rec['local']['v'][2]:.1e} att {rec['local']['att'][2]:.1e} store {rec['local']['store'][2]:.1e} xa {rec['local']['xa'][2]:.1e} xf {rec['local']['xf'][2]:.1e}",
              flush=True)

    # logits: exact, GPU (its final residual through the exact head) and every state, at the exact top-20 ids
    w_out = R.dequant_q4k(ts["output.weight"]).T.contiguous()
    g_out = R.f32(ts["output_norm.weight"])

    def head(x, b0, b1):
        return torch.tanh(((R.rms(x[b0:b1], EPS) * g_out) @ w_out) * logit_scale / softcap) * softcap

    finals = {"gpu": xg_prev}
    finals.update({n: (x if x is not None else xe_prev) for n, x in xs.items()})
    res = {n: {"at": np.zeros((T, 20), np.float32)} for n in finals}
    ref_top = np.zeros((T, 20), np.float32)
    ref_ids = np.zeros((T, 20), np.int64)
    for b in range(0, T, 128):
        lg = head(xe_prev, b, b + 128)
        val, idx = torch.topk(lg, 20, dim=-1)
        ref_top[b:b + 128], ref_ids[b:b + 128] = val.numpy(), idx.numpy()
        del lg
        cols = w_out[:, idx.reshape(-1)].T.reshape(idx.shape[0], 20, D)      # the 20 columns of every position
        for n, x in finals.items():
            y = R.rms(x[b:b + 128], EPS) * g_out
            res[n]["at"][b:b + 128] = (torch.tanh(torch.einsum("td,tkd->tk", y, cols) * logit_scale / softcap) * softcap).numpy()
        del cols
    out["logits"] = {}
    margin = ref_top[:, 0] - ref_top[:, 1]
    for n in finals:
        d = np.abs(res[n]["at"] - ref_top)
        per = d.max(1)
        order = np.argsort(-per)[:5]
        flips = [int(t) for t in range(T) if res[n]["at"][t].argmax() != 0]
        out["logits"][n] = {"mean": float(d.mean()), "max": float(per.max()), "max_pos": int(per.argmax()), "flips": [[t, float(margin[t])] for t in flips],
                            "top5": [[int(t), float(per[t]), int(d[t].argmax()) + 1, float(margin[t])] for t in order], "at_positions": [float(per[t]) for t in POS]}
        print(f"logits {n}: mean {d.mean():.5f} max {per.max():.4f} @{int(per.argmax())} flips {[(t, round(float(margin[t]), 4)) for t in flips]}", flush=True)
    json.dump(out, open(os.path.join(out_dir, "trace.json"), "w"))
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
