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
s = {c: solved(c) for c in ("T512", "T3000", "T8192", "T16384", "DYN")}
why = None
# plan 2 (2026-12-20, before any sweep run): the only skip is the longest fixed budget when the next shorter one already lost
if cond == "T16384" and None not in (s["T3000"], s["T8192"], s["T512"]) and s["T8192"] < s["T3000"] and s["T8192"] < s["T512"]:
    why = f"T8192 solved {s['T8192']}, fewer than T3000 ({s['T3000']}) and T512 ({s['T512']}): a still longer fixed budget is not tried"
print(f"{cond}: {'skipped: ' + why if why else 'run'} (solved so far: {s})")
sys.exit(1 if why else 0)
