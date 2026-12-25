#!/usr/bin/env python3
"""Muse Glimmer precision study, task 1: how the two float16 sources interact (CPU only).

  CUDA_VISIBLE_DEVICES= python3 -I interact.py <model.gguf> <study_tools_dir> <out_dir> --ref REF_DUMP --A DIR --B DIR --C DIR --D DIR
        --positions scripts/prec/positions_long2675.txt [--threads 12]

A = scalar linears + float32 K/V, B = scalar + float16 K/V, C = Tensor-Core linears + float32 K/V, D = both (default);
each DIR a dump of tests/muse_diag_dump (L<k>.xa.f32, L<k>.xf.f32 of every position), REF_DUMP the exact pass.
With eB = B - A, eC = C - A, eD = D - A (signed, per position, a vector over the 6,656 residual elements):
  cos(eB, eC), <eB, eC>
  lin     = |eB + eC| / (|eB| + |eC|)          1 = the errors add in phase, 0.71 = orthogonal with equal norms, 0 = cancel
  dnorm   = |eD| / (|eB| + |eC|)               the same for what the default really does
  dlin    = |eD| / |eB + eC|                   below 1: D is smaller than the linear sum of the two sources
  nonlin  = |eD - (eB + eC)| / |eB + eC|       size of the interaction term (0 = the errors superpose linearly)
  cos(eD, eB + eC)
Per layer and point (xa, xf): quantiles over ALL positions and the values at the problem positions; the same for the
logits at the reference top-20 ids of every position (final residual through the exact head). Saved signed error
vectors (problem + extra + control positions): <out_dir>/err_<xa|xf>.npz ([config][layer][position][6656], minus A
and minus the reference) and err_logits.npz ([config][position][n_vocab]).
"""
import json
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import torch

args = sys.argv[1:]
path, tools_dir, out_dir = args[:3]
opt = {"--threads": "12", "--ref": "", "--A": "", "--B": "", "--C": "", "--D": "", "--positions": ""}
for i, a in enumerate(args):
    if a in opt:
        opt[a] = args[i + 1]
sys.path.insert(0, tools_dir)
import torch_ref as R  # noqa: E402
from gguf import GGUFReader  # noqa: E402

torch.set_num_threads(int(opt["--threads"]))
torch.set_grad_enabled(False)
os.makedirs(out_dir, exist_ok=True)
groups = {ln.split()[0]: [int(v) for v in ln.split()[1].split(",")] for ln in open(opt["--positions"]) if ln.strip()}
SEL = sum(groups.values(), [])
CFG = ["A", "B", "C", "D"]
QS = [0.1, 0.5, 0.9, 0.99]


def load(d, il, name):
    return torch.from_numpy(np.fromfile(os.path.join(d, f"L{il}.{name}.f32"), np.float32).reshape(-1, R.D)).double()


def nrm(x):
    return x.pow(2).sum(-1).sqrt()


def relate(eB, eC, eD):
    """per-row statistics of the three signed error matrices [T][n]"""
    nB, nC, nD = nrm(eB), nrm(eC), nrm(eD)
    s = eB + eC
    ns = nrm(s)
    tiny = 1e-300
    return {"nB": nB, "nC": nC, "nD": nD, "cosBC": (eB * eC).sum(-1) / (nB * nC).clamp_min(tiny), "lin": ns / (nB + nC).clamp_min(tiny), "dnorm": nD / (nB + nC).clamp_min(tiny),
            "dlin": nD / ns.clamp_min(tiny), "nonlin": nrm(eD - s) / ns.clamp_min(tiny), "cosDS": (eD * s).sum(-1) / (nD * ns).clamp_min(tiny),
            "cosDB": (eD * eB).sum(-1) / (nD * nB).clamp_min(tiny), "cosDC": (eD * eC).sum(-1) / (nD * nC).clamp_min(tiny)}


def summarize(st):
    o = {}
    for k, v in st.items():
        o[k] = {"q": [float(torch.quantile(v, q)) for q in QS], "mean": float(v.mean()), "max": float(v.max()), "argmax": int(v.argmax()),
                "problem": [float(v[p]) for p in groups["problem"]], "control_median": float(v[groups["control"]].median())}
    return o


out = {"groups": groups, "quantiles": QS, "layers": []}
T = None
keep = {pt: np.zeros((len(CFG), R.N_LAYER, len(SEL), R.D), np.float32) for pt in ("xa", "xf")}
keep_ref = {pt: np.zeros((len(CFG), R.N_LAYER, len(SEL), R.D), np.float32) for pt in ("xa", "xf")}
last = {}
for il in range(R.N_LAYER):
    rec = {"layer": il, "kind": "global" if il % 4 == 3 else "local"}
    for pt in ("xa", "xf"):
        ref = load(opt["--ref"], il, pt)
        x = {c: load(opt["--" + c], il, pt) for c in CFG}
        T = ref.shape[0]
        for ci, c in enumerate(CFG):
            keep[pt][ci, il] = (x[c][SEL] - x["A"][SEL]).float().numpy()
            keep_ref[pt][ci, il] = (x[c][SEL] - ref[SEL]).float().numpy()
        st = relate(x["B"] - x["A"], x["C"] - x["A"], x["D"] - x["A"])
        rn = nrm(ref)
        st["relA_ref"] = nrm(x["A"] - ref) / rn
        for c in "BCD":
            st["rel" + c + "_A"] = st["n" + c] / rn
            st["rel" + c + "_ref"] = nrm(x[c] - ref) / rn
        rec[pt] = summarize(st)
        if il == R.N_LAYER - 1 and pt == "xf":
            last = dict(x, ref=ref)
    out["layers"].append(rec)
    x = rec["xf"]
    print(f"layer {il:2d} {rec['kind']:6s} xf rel err vs A median B {x['relB_A']['q'][1]:.2e} C {x['relC_A']['q'][1]:.2e} D {x['relD_A']['q'][1]:.2e} | cos(eB,eC) med {x['cosBC']['q'][1]:+.3f} "
          f"lin {x['lin']['q'][1]:.3f} dnorm {x['dnorm']['q'][1]:.3f} dlin {x['dlin']['q'][1]:.3f} nonlin {x['nonlin']['q'][1]:.3f} cos(eD,eB+eC) {x['cosDS']['q'][1]:+.3f}", flush=True)
for pt in ("xa", "xf"):
    np.savez_compressed(os.path.join(out_dir, f"err_{pt}.npz"), minus_A=keep[pt], minus_ref=keep_ref[pt], positions=np.array(SEL), configs=np.array(CFG))

# ---- logits: the final residuals through the exact head
r = GGUFReader(path, "r")
ts = {t.name: t for t in r.tensors}
logit_scale = float(r.fields["muse-glimmer.logit_scale"].parts[-1][0])
softcap = float(r.fields["muse-glimmer.final_logit_softcapping"].parts[-1][0])
w_out = R.dequant_q4k(ts["output.weight"]).T.contiguous()
g_out = R.f32(ts["output_norm.weight"])


def head(x):
    return (torch.tanh(((R.rms(x.float(), R.EPS) * g_out) @ w_out) * logit_scale / softcap) * softcap).double()


e20 = {c: [] for c in "ABCD"}       # signed error against the reference at the reference top-20 ids
margin = []
for b in range(0, T, 128):
    lr = head(last["ref"][b:b + 128])
    val, idx = torch.topk(lr, 20, dim=-1)
    margin.append(val[:, 0] - val[:, 1])
    for c in "ABCD":
        e20[c].append(torch.gather(head(last[c][b:b + 128]), 1, idx) - val)
    del lr
e20 = {c: torch.cat(v) for c, v in e20.items()}
margin = torch.cat(margin)
lg = {}
st = relate(e20["B"] - e20["A"], e20["C"] - e20["A"], e20["D"] - e20["A"])
lg["relation_top20"] = summarize(st)
lg["dist"] = {}
for c in "ABCD":
    a = e20[c].abs()
    per = a.amax(-1)
    lg["dist"][c] = {"mean": float(a.mean()), "rms": float(a.pow(2).mean().sqrt()), "q": {str(q): float(torch.quantile(a.reshape(-1), q)) for q in (0.5, 0.9, 0.99, 0.999, 0.9999)},
                     "max": float(a.max()), "argmax": int(per.argmax()), "per_position_max_q": {str(q): float(torch.quantile(per, q)) for q in (0.5, 0.9, 0.99, 0.999)},
                     "n_pos_over_0.05": int((per > 0.05).sum()), "n_pos_over_0.1": int((per > 0.1).sum()), "n_pos_over_0.2": int((per > 0.2).sum()), "n_pos_over_0.5": int((per > 0.5).sum()),
                     "worst": [[int(p), float(per[p]), float(margin[p])] for p in torch.argsort(per, descending=True)[:10]]}
    print(f"logits {c} - ref at the reference top-20: mean {lg['dist'][c]['mean']:.5f} rms {lg['dist'][c]['rms']:.5f} q {lg['dist'][c]['q']} max {lg['dist'][c]['max']:.4f} @{lg['dist'][c]['argmax']}"
          f"  positions over 0.05/0.1/0.2/0.5: {lg['dist'][c]['n_pos_over_0.05']}/{lg['dist'][c]['n_pos_over_0.1']}/{lg['dist'][c]['n_pos_over_0.2']}/{lg['dist'][c]['n_pos_over_0.5']}", flush=True)
# rank correlation of the per-position maxima between configurations: do the same positions suffer?
pm = {c: e20[c].abs().amax(-1) for c in "BCD"}
def spearman(a, b):
    ra, rb = torch.argsort(torch.argsort(a)).double(), torch.argsort(torch.argsort(b)).double()
    return float(((ra - ra.mean()) * (rb - rb.mean())).sum() / ((ra - ra.mean()).pow(2).sum().sqrt() * (rb - rb.mean()).pow(2).sum().sqrt()))
lg["spearman_per_position_max"] = {"B,C": spearman(pm["B"], pm["C"]), "B,D": spearman(pm["B"], pm["D"]), "C,D": spearman(pm["C"], pm["D"])}
print("spearman of the per-position maxima:", lg["spearman_per_position_max"])
x = lg["relation_top20"]
print(f"logit errors (top-20 vectors): cos(eB,eC) q {x['cosBC']['q']} lin {x['lin']['q']} dnorm {x['dnorm']['q']} dlin {x['dlin']['q']} nonlin {x['nonlin']['q']} cos(eD,eB+eC) {x['cosDS']['q']}")
print("  at the problem positions: dlin", x["dlin"]["problem"], "nonlin", x["nonlin"]["problem"], "cosBC", x["cosBC"]["problem"])
# full logit vectors at the selected positions
full = np.zeros((4, len(SEL), w_out.shape[1]), np.float32)
lr = head(last["ref"][SEL])
for ci, c in enumerate(CFG):
    full[ci] = (head(last[c][SEL]) - lr).float().numpy()
np.savez_compressed(os.path.join(out_dir, "err_logits.npz"), minus_ref=full, positions=np.array(SEL), configs=np.array(CFG))
out["logits"] = lg
json.dump(out, open(os.path.join(out_dir, "interact.json"), "w"))
print("done")
