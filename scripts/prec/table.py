#!/usr/bin/env python3
"""Precision study: the multi-prompt table from metrics.py results.  python3 table.py <metrics dir> prompt[:run,run..] ...
One row per prompt, range and run; PASS/FAIL against the fixed limits (mean <= 0.015, max <= 0.05 short / 0.5 long,
top-1 >= 99.5 % with flips only at reference margins < 0.05, hidden relative L2 <= 3e-3 over all positions).
The 0.05 maximum is applied to prompts below 1,024 tokens. COMPACT=1 in the environment: the whole-prompt range
only and fewer columns (the document's table); "prompt:run=label" renames a run."""
import json
import os
import sys

d = sys.argv[1]
COMPACT = bool(os.environ.get("COMPACT"))
if COMPACT:
    print("| prompt, tokens | run | mean / max abs dlogit | live max | top-1 %, flips (margin >= 0.05) | hidden: all / worst (positions > 3e-3) | KL mean / max | TV max | sampled token equal % | limits |")
    print("|---|---|---|---|---|---|---|---|---|---|")
else:
  print("| prompt (positions) | run | mean / max abs dlogit (limit metric) | max at candidates with p >= 1e-3 | top-1 %, flips (at margin >= 0.05) | hidden rel L2: all / worst position (positions > 3e-3) "
      "| KL mean / max | TV max | sampled token equal % | top-k 64 set equal %, non-shared mass mean / max | limits |")
  print("|---|---|---|---|---|---|---|---|---|---|---|")
for arg in sys.argv[2:]:
    name, _, sel = arg.partition(":")
    j = json.load(open(os.path.join(d, name + ".json")))
    labels = dict(x.split("=") if "=" in x else (x, x) for x in sel.split(",") if x)
    for run, rr in j["runs"].items():
        if sel and run not in labels:
            continue
        for rn, o in rr.items():
            lo, hi = o["positions"]
            short = hi <= 2048 and j["T"] <= 2048 and j["T"] < 1024
            lim_max = 0.05 if short else 0.5
            fails = []
            if o["limit"]["mean"] > 0.015:
                fails.append("mean")
            if o["limit"]["max"] > lim_max:
                fails.append(f"max>{lim_max:g}")
            if o["argmax"]["mean"] < 0.995:
                fails.append("top-1")
            if o["flips_margin_ge_0.05"]:
                fails.append("flip margin")
            if "hidden" in o and o["hidden"]["total"] > 3e-3:
                fails.append("hidden")
            h = o.get("hidden")
            lv = o.get("live")
            if COMPACT:
                if rn != "all":
                    continue
                print(f"| {name.rstrip('stfe')}, {j['T']:,} | {labels.get(run, run)} | {o['limit']['mean']:.5f} / {o['limit']['max']:.3f} | {lv['max']:.3f} | {100 * o['argmax']['mean']:.2f}, {len(o['flips'])} ({o['flips_margin_ge_0.05']}) "
                      f"| {h['total']:.1e} / {h['max']:.1e} ({h['over_3e-3']}) | {o['kl']['mean']:.1e} / {o['kl']['max']:.1e} | {o['tv']['max']:.1e} | {100 * o['sample_id']['mean']:.2f} "
                      f"| {'pass' if not fails else 'FAIL: ' + ', '.join(fails)} |")
                continue
            print(f"| {name} {rn} ({lo}..{hi - 1}) | {run} | {o['limit']['mean']:.5f} / {o['limit']['max']:.3f} | {lv['max']:.3f} | {100 * o['argmax']['mean']:.2f}, {len(o['flips'])} ({o['flips_margin_ge_0.05']}) "
                  f"| {h['total']:.1e} / {h['max']:.1e} ({h['over_3e-3']}) | {o['kl']['mean']:.1e} / {o['kl']['max']:.1e} | {o['tv']['max']:.1e} | {100 * o['sample_id']['mean']:.2f} "
                  f"| {100 * o['topk_set']['mean']:.1f}, {o['mass_ref_only']['mean']:.1e} / {o['mass_ref_only']['max']:.1e} | {'PASS' if not fails else 'FAIL: ' + ', '.join(fails)} |")
