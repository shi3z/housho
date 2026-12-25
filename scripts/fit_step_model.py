#!/usr/bin/env python3
"""Step model of the scheduler from a step log (HOUSHO_STEP_LOG): t = a + b * D + c * P per step,
D = decoding rows, P = prompt rows of the step. Ordinary least squares over all steps, and over the pure decode steps
alone (t = a + b * D). The context length of the rows is not in the log, so it is not in the model: a, b, c are
averages over the contexts of the run.

usage: fit_step_model.py <step log> [--json OUT]
"""
import json, sys

def solve(A, y):
    n = len(A)
    M = [row[:] + [v] for row, v in zip(A, y)]
    for i in range(n):
        p = max(range(i, n), key=lambda r: abs(M[r][i]))
        if abs(M[p][i]) < 1e-12: return None
        M[i], M[p] = M[p], M[i]
        for r in range(n):
            if r != i:
                f = M[r][i] / M[i][i]
                M[r] = [a - f * b for a, b in zip(M[r], M[i])]
    return [M[i][n] / M[i][i] for i in range(n)]

def ols(rows, cols):
    k = len(cols) + 1
    X = [[1.0] + [r[c] for c in cols] for r in rows]
    y = [r["t"] for r in rows]
    A = [[sum(x[i] * x[j] for x in X) for j in range(k)] for i in range(k)]
    b = [sum(x[i] * v for x, v in zip(X, y)) for i in range(k)]
    w = solve(A, b)
    if not w: return None
    pred = [sum(wi * xi for wi, xi in zip(w, x)) for x in X]
    mean = sum(y) / len(y)
    ss_res = sum((v - p) ** 2 for v, p in zip(y, pred)); ss_tot = sum((v - mean) ** 2 for v in y) or 1.0
    return {"coef": w, "r2": 1 - ss_res / ss_tot, "rmse_ms": (ss_res / len(y)) ** 0.5, "n": len(y)}

def main():
    rows = []
    for line in open(sys.argv[1]):
        if line.startswith("#"): continue
        f = line.split()
        if len(f) < 4: continue
        rows.append({"t": float(f[1]), "D": float(f[2]), "P": float(f[3]), "post": float(f[6]) if len(f) > 6 else 0.0})
    out = {"steps": len(rows)}
    if len(rows) < 10:
        print("too few steps"); return
    full = ols(rows, ["D", "P"])
    pure = [r for r in rows if r["P"] == 0 and r["D"] > 0]
    pf = [r for r in rows if r["D"] == 0 and r["P"] > 0]
    tot = sum(r["t"] for r in rows)
    out["all_steps"] = full and {"a_ms": full["coef"][0], "b_ms_per_decode_row": full["coef"][1], "c_ms_per_prompt_row": full["coef"][2], "r2": full["r2"], "rmse_ms": full["rmse_ms"], "n": full["n"]}
    p = ols(pure, ["D"]) if len(pure) >= 10 else None
    out["pure_decode_steps"] = p and {"a_ms": p["coef"][0], "b_ms_per_decode_row": p["coef"][1], "r2": p["r2"], "rmse_ms": p["rmse_ms"], "n": p["n"]}
    q = ols(pf, ["P"]) if len(pf) >= 10 else None
    out["prefill_only_steps"] = q and {"a_ms": q["coef"][0], "c_ms_per_prompt_row": q["coef"][1], "r2": q["r2"], "rmse_ms": q["rmse_ms"], "n": q["n"]}
    kinds = {"pure decode": pure, "mixed": [r for r in rows if r["P"] > 0 and r["D"] > 0], "prefill only": pf}
    out["time_by_kind"] = {k: {"steps": len(v), "s": sum(r["t"] for r in v) / 1e3, "share": sum(r["t"] for r in v) / tot} for k, v in kinds.items()}
    edges = [(0, 0), (1, 1), (2, 4), (5, 8), (9, 16), (17, 32), (33, 64), (65, 128), (129, 10 ** 9)]
    hist = []
    for lo, hi in edges:
        v = [r for r in rows if lo <= r["D"] <= hi]
        hist.append({"decode_rows": f"{lo}" if lo == hi else (f"{lo}-{hi}" if hi < 10 ** 9 else f"{lo}+"), "steps": len(v), "time_share": sum(r["t"] for r in v) / tot})
    out["decode_rows_hist"] = hist
    out["mean_decode_rows_time_weighted"] = sum(r["t"] * r["D"] for r in rows) / tot
    out["mean_decode_rows_per_step"] = sum(r["D"] for r in rows) / len(rows)
    out["post_step_ms_mean"] = sum(r["post"] for r in rows) / len(rows)
    if full:
        print(f"all {full['n']} steps: t = {full['coef'][0]:.2f} + {full['coef'][1]:.3f} * D + {full['coef'][2]:.4f} * P ms  (R2 {full['r2']:.3f}, rmse {full['rmse_ms']:.1f} ms)")
    if p: print(f"pure decode steps ({p['n']}): t = {p['coef'][0]:.2f} + {p['coef'][1]:.3f} * D ms  (R2 {p['r2']:.3f}, rmse {p['rmse_ms']:.1f} ms)")
    if q: print(f"prefill-only steps ({q['n']}): t = {q['coef'][0]:.2f} + {q['coef'][1]:.4f} * P ms  (R2 {q['r2']:.3f})")
    print("time by step kind: " + ", ".join(f"{k} {v['share'] * 100:.1f} % ({v['steps']} steps)" for k, v in out["time_by_kind"].items()))
    print("decoding rows per step, time-weighted mean %.2f (per step %.2f); histogram (rows: steps, time share): " % (out["mean_decode_rows_time_weighted"], out["mean_decode_rows_per_step"])
          + "; ".join(f"{h['decode_rows']}: {h['steps']}, {h['time_share'] * 100:.1f} %" for h in hist if h["steps"]))
    if "--json" in sys.argv: json.dump(out, open(sys.argv[sys.argv.index("--json") + 1], "w"), indent=1)

main()
