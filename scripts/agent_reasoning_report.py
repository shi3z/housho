#!/usr/bin/env python3
"""Reasoning and visible tokens per turn of the sessions of a Harbor job (server ledger: serve/ledger/s*.turns.jsonl,
fields generated and thinking per turn; visible = generated - thinking, i.e. the answer, tool calls and framing).
usage: agent_reasoning_report.py <job dir> [--json OUT]"""
import glob, json, os, sys
job = sys.argv[1].rstrip("/")
turns = []; per = []
for f in sorted(glob.glob(os.path.join(job, "serve", "ledger", "s*.turns.jsonl"))):
    rows = [json.loads(l) for l in open(f) if l.strip()]
    if not rows: continue
    g = sum(r.get("generated", 0) for r in rows); t = sum(r.get("thinking", 0) for r in rows)
    per.append({"session": os.path.basename(f).split(".")[0], "turns": len(rows), "generated": g, "reasoning": t, "prompt": sum(r.get("prompt", 0) for r in rows),
                "stops": sorted({r.get("stop", "?") for r in rows})})
    turns += rows
def pct(v, p):
    v = sorted(v); return v[min(len(v) - 1, int(p * len(v)))] if v else None
th = [r.get("thinking", 0) for r in turns]; ge = [r.get("generated", 0) for r in turns]; vi = [g - t for g, t in zip(ge, th)]
out = {"job": os.path.basename(job), "sessions": len(per), "turns": len(turns), "generated": sum(ge), "reasoning": sum(th), "visible_and_tool_calls": sum(vi),
       "reasoning_share": sum(th) / max(1, sum(ge)),
       "reasoning_per_turn": {"mean": sum(th) / max(1, len(th)), "p50": pct(th, .5), "p90": pct(th, .9), "p99": pct(th, .99), "max": max(th) if th else None},
       "visible_per_turn": {"mean": sum(vi) / max(1, len(vi)), "p50": pct(vi, .5), "p90": pct(vi, .9), "max": max(vi) if vi else None},
       "stops": {s: sum(1 for r in turns if r.get("stop") == s) for s in sorted({r.get("stop", "?") for r in turns})}, "per_session": per}
r = out["reasoning_per_turn"]; v = out["visible_per_turn"]
print(f"{out['job']}: {out['sessions']} sessions, {out['turns']} turns, generated {out['generated']} = reasoning {out['reasoning']} ({out['reasoning_share'] * 100:.1f} %) + visible/tool calls {out['visible_and_tool_calls']}")
print(f"  reasoning tokens per turn: mean {r['mean']:.0f}, p50 {r['p50']}, p90 {r['p90']}, p99 {r['p99']}, max {r['max']}; visible + tool-call tokens per turn: mean {v['mean']:.0f}, p50 {v['p50']}, p90 {v['p90']}, max {v['max']}")
print(f"  turn stops: {out['stops']}")
if "--json" in sys.argv: json.dump(out, open(sys.argv[sys.argv.index("--json") + 1], "w"), indent=1)
