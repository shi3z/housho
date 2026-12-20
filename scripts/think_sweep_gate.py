#!/usr/bin/env python3
"""Stopping rules of the thinking-budget sweep, fixed before any result existed (docs/think-budget-protocol.md).
usage: think_sweep_gate.py <out dir> <task set tag> <condition>   -> exit 0: run it, exit 1: skip it (reason printed)
Only finished runs are read (summary.json, "solved"); a run is never cut while it is in progress."""
import json, os, sys
out, tag, cond = sys.argv[1:4]
def solved(c):
    for name in ([f"{tag}_think_{c}"] + (["pilot_D_1"] if c == "T3000" and tag == "pilot" else [])):
        p = os.path.join(out, name, "summary.json")
        if os.path.exists(p): return json.load(open(p)).get("solved")
    return None
s = {c: solved(c) for c in ("T256", "T512", "T1024", "T3000", "T8192")}
why = None
if cond == "T256" and None not in (s["T512"], s["T1024"], s["T3000"]) and s["T512"] < s["T1024"] and s["T512"] < s["T3000"]:
    why = f"T512 solved {s['T512']}, fewer than T1024 ({s['T1024']}) and T3000 ({s['T3000']}): a still shorter budget is not tried"
if cond == "T8192" and None not in (s["T512"], s["T1024"], s["T3000"]) and s["T3000"] < s["T1024"] and s["T3000"] < s["T512"]:
    why = f"T3000 solved {s['T3000']}, fewer than T1024 ({s['T1024']}) and T512 ({s['T512']}): a still longer budget is not tried"
print(f"{cond}: {'skipped: ' + why if why else 'run'} (solved so far: {s})")
sys.exit(1 if why else 0)
