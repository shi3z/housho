#!/usr/bin/env python3
"""A synthetic trace for tests/trace_replay.cpp: N logical agents that all start at once, read a first prompt, then
alternate short generations and short tool results until their context is just below a target length. No compaction.
The shape is invented (it is NOT a recording of agents): use it for capacity and scheduler checks only.
usage: make_synth_trace.py N CONTEXT [--gen 200] [--tool-rows 50] [--turns 8] [--tool-s 0.5] [--prefix 2152] > trace.json"""
import json, sys
a = sys.argv[1:]
n, ctx = int(a[0]), int(a[1])
opt = {"--gen": 200, "--tool-rows": 50, "--turns": 8, "--tool-s": 0.5, "--prefix": 2152}
i = 2
while i < len(a): opt[a[i]] = float(a[i + 1]); i += 2
gen, rows, turns, prefix = int(opt["--gen"]), int(opt["--tool-rows"]), int(opt["--turns"]), int(opt["--prefix"])
first = ctx - 64 - turns * gen - (turns - 1) * rows          # 64 positions of margin below the target
assert first > prefix, "context too short for these turns"
ts = [{"prompt": first if t == 0 else rows, "gen": gen, "tool_s": opt["--tool-s"], "end_s": 0.0} for t in range(turns)]
sessions = [{"id": f"s{k}", "start_s": 0.0, "compactions": "none", "turns": ts} for k in range(n)]
tot = {"sessions": n, "turns": n * turns, "generated": n * turns * gen, "prompt": n * (first + (turns - 1) * rows), "final_context": first + turns * gen + (turns - 1) * rows}
json.dump({"format": "housho-trace-1", "source_job": f"synthetic_{n}x{ctx}", "system_prefix": prefix, "reference": {}, "totals": tot, "sessions": sessions}, sys.stdout)
