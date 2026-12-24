#!/usr/bin/env python3
"""Where the prompt-row time goes: table from MUSE_STEP_STATS lines (HOUSHO_MUSE_STEP_STATS=1, src/native/cuda/muse_model.cu).

usage: prefill_gap.py <log with "STATS <run> {json}" or "MUSE_STEP_STATS {json}" lines, or a /v1/stats sample file (.jsonl)>
                      [--run NAME] [--ref-ms-per-row X]

Per class of step (kind x rows of the step x mean position): steps, prompt rows, time, and the time charged to prompt
rows (step time x prompt rows / rows of the step: an ATTRIBUTION inside mixed steps, the step time itself is measured).
ms per prompt row against a reference (--ref-ms-per-row, e.g. the cold synthetic bench; default: the fastest class
with at least 2 % of the prompt rows) gives the excess time of each class: that column adds up to the whole gap.
With component times (HOUSHO_MUSE_PROFILE=1) a second table gives ms per row by component for the largest classes.
host_enqueue_ms is the host time of the step up to its last launch; wait_ms the wait for the GPU after it.
"""
import json, sys

def load(path, run):
    rows = []
    if path.endswith(".jsonl"):
        last = None
        for line in open(path):
            try: j = json.loads(line)
            except Exception: continue
            if j.get("memory", {}).get("step_stats"): last = j["memory"]["step_stats"]
        return last or []
    for line in open(path, errors="replace"):
        if line.startswith("STATS "):
            name, _, js = line[6:].partition(" ")
            if run and name != run: continue
        elif line.startswith("MUSE_STEP_STATS "):
            js = line[16:]
        else:
            continue
        try: rows.append(json.loads(js))
        except Exception: pass
    return rows

def main():
    a = sys.argv[1:]
    run = a[a.index("--run") + 1] if "--run" in a else None
    ref = float(a[a.index("--ref-ms-per-row") + 1]) if "--ref-ms-per-row" in a else None
    rows = load(a[0], run)
    if not rows: sys.exit("no step statistics in " + a[0])
    for r in rows:
        r["time_ms"] = r["steps"] * r["step_ms"]
        r["ptime_ms"] = r["time_ms"] * r["prompt_rows"] / max(1, r["rows_total"])
    P = sum(r["prompt_rows"] for r in rows); T = sum(r["time_ms"] for r in rows); PT = sum(r["ptime_ms"] for r in rows)
    D = sum(r["decode_rows"] for r in rows)
    if not P: sys.exit("no prompt rows")
    if ref is None:
        c = [r["ptime_ms"] / r["prompt_rows"] for r in rows if r["prompt_rows"] >= 0.02 * P]
        ref = min(c)
    enq = sum(r["steps"] * r["host_enqueue_ms"] for r in rows); wait = sum(r["steps"] * r["wait_ms"] for r in rows)
    print("%s: %d steps, %.1f s in steps; prompt rows %d, decode rows %d; time charged to prompt rows %.1f s = %.0f rows/s (%.3f ms/row); reference %.3f ms/row = %.0f rows/s"
          % (run or a[0].split("/")[-1], sum(r["steps"] for r in rows), T / 1e3, P, D, PT / 1e3, P / (PT / 1e3), PT / P, ref, 1e3 / ref))
    print("host time up to the last launch %.1f s (%.1f %% of step time), wait for the GPU after it %.1f s (%.1f %%)" % (enq / 1e3, 100 * enq / T, wait / 1e3, 100 * wait / T))
    gap = PT - P * ref
    print("gap to the reference: %.1f s (%.0f %% of the prompt-row time)" % (gap / 1e3, 100 * gap / PT))
    print("| kind | rows/step | position | steps | rows mean | prompt rows % | prompt time % | ms/prompt row | x ref | excess s | % of gap | enqueue ms | wait ms |")
    print("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in sorted(rows, key=lambda r: -r["ptime_ms"]):
        if r["prompt_rows"] == 0: continue
        mpr = r["ptime_ms"] / r["prompt_rows"]; ex = r["ptime_ms"] - r["prompt_rows"] * ref
        print("| %s | %s | %s | %d | %.1f | %.1f | %.1f | %.3f | %.2f | %.1f | %.1f | %.2f | %.2f |" % (r["kind"], r["rows"], r["pos"], r["steps"], r["rows_mean"], 100 * r["prompt_rows"] / P,
              100 * r["ptime_ms"] / PT, mpr, mpr / ref, ex / 1e3, 100 * ex / gap if gap > 0 else 0, r["host_enqueue_ms"], r["wait_ms"]))
    def agg(key, title):
        d = {}
        for r in rows:
            if not r["prompt_rows"]: continue
            e = d.setdefault(r[key], [0, 0.0]); e[0] += r["prompt_rows"]; e[1] += r["ptime_ms"]
        print(title + ": " + "; ".join("%s: %.1f %% of prompt rows, %.3f ms/row, excess %.1f s (%.0f %% of gap)" % (k, 100 * v[0] / P, v[1] / v[0], (v[1] - v[0] * ref) / 1e3, 100 * (v[1] - v[0] * ref) / gap if gap > 0 else 0) for k, v in sorted(d.items(), key=lambda kv: -kv[1][1])))
    agg("kind", "by kind of step"); agg("rows", "by rows of the step"); agg("pos", "by mean position")
    # components
    comp = sorted({k for r in rows for k in r.get("prof_ms", {})})
    if comp:
        groups = {"attention": ("attn",), "products (Q,K,V,O,FFN,gate)": ("q", "kv", "o", "ffn", "gate"), "norms + input prep": ("norm", "prep", "silu", "embed"), "head + argmax": ("head", "argmax")}
        def group(name):
            n = name.lower()
            if "attn" in n or "attention" in n: return "attention"
            if "kprep" in n.replace("_", "").replace(" ", "") or "k prep" in n or "kv write" in n: return "K norm + K/V write"
            if "head" in n or "argmax" in n: return "head + argmax"
            if any(x in n for x in ("norm", "prep", "silu", "embed")): return "norms + input prep"
            return "products (Q,K,V,O,FFN,gate)"
        gs = sorted({group(c) for c in comp})
        print("\ncomponent times (stream events), ms per row of the step; 'other' = step time - events (host launch latency before the first kernel, readback, idle gaps)")
        print("| kind | rows/step | position | " + " | ".join(gs) + " | events sum ms/step | step ms | other ms/step |")
        print("|---|---|---|" + "---:|" * (len(gs) + 3))
        for r in sorted(rows, key=lambda r: -r["time_ms"])[:14]:
            pm = r.get("prof_ms", {})
            if not pm: continue
            tot = sum(pm.values()); g = {k: 0.0 for k in gs}
            for c, v in pm.items(): g[group(c)] += v
            print("| %s | %s | %s | " % (r["kind"], r["rows"], r["pos"]) + " | ".join("%.4f" % (g[k] / r["rows_mean"]) for k in gs) + " | %.2f | %.2f | %.2f |" % (tot, r["step_ms"], r["step_ms"] - tot))
        print("component names: " + ", ".join(comp))

main()
