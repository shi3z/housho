#!/usr/bin/env python3
"""Precision study, stage 2: the same runs against the three references (which numbers use which reference).
  python3 ref_table.py <old metrics dir> <metrics2 dir>      (results of run_metrics.sh and run_metrics2.sh ... base)"""
import json
import os
import sys

old, new = sys.argv[1:3]
names = {"D": "default", "A": "scalar FP32 + float32 K/V", "split_all_tc32": "high-precision arm"}
print("| prompt | run | vs old reference (float32 pass, float32 RoPE angle): mean / max abs dlogit, hidden | vs float32 pass with float64 angle | vs float64 pass |\n|---|---|---|---|---|")
for p in ["gen615", "code1500", "long2675", "ja3100", "agent4200", "doc8700"]:
    js = {}
    for ref, fn in (("exact", f"{old}/{p}.json"), ("rope64", f"{new}/{p}.rope64.base.json"), ("f64", f"{new}/{p}.f64.base.json")):
        if os.path.exists(fn):
            js[ref] = json.load(open(fn))["runs"]

    def cell(ref, run):
        r = js.get(ref, {}).get(run)
        if not r:
            return "-"
        a = r["all"]
        return f"{a['limit']['mean']:.5f} / {a['limit']['max']:.3f}, {a['hidden']['total']:.1e}"
    for run in ["D", "A", "split_all_tc32", f"{p}_exact", f"{p}_rope64"]:
        lab = names.get(run, "old reference itself" if run.endswith("exact") else "float64-angle pass itself")
        print(f"| {p} | {lab} | {cell('exact', run)} | {cell('rope64', run)} | {cell('f64', run)} |")
