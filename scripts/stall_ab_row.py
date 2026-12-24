#!/usr/bin/env python3
"""One line per job of the stall-append A/B (docs/muse-stall-append-protocol.md), from summary.json, reasoning.json,
session.json events and the time-budget json. usage: stall_ab_row.py <job dir> [more]"""
import json, glob, sys, os, collections
for job in sys.argv[1:]:
    j = json.load(open(job + "/summary.json")); u = j["useful_throughput"]; k = u["prefill_by_kind"]
    again = sum(v for n, v in k.items() if n.startswith("again"))
    ev = collections.Counter(); app = 0; stalls = 0; maxlen = 0
    for f in glob.glob(job + "/serve/s*/session.json"):
        s = json.load(open(f))
        for e in s.get("events", []):
            if (e.get("kind") or e.get("type") or e.get("event")) == "compaction": ev[e.get("reason") or e.get("cause")] += 1
        r = s.get("result", s); app += r.get("stall_appends", 0) or 0; stalls += r.get("stalls", 0) or 0
    tb = {}
    p = os.path.dirname(job.rstrip("/")) + "/_analysis/" + os.path.basename(job.rstrip("/")) + ".time_budget.json"
    if os.path.exists(p): tb = json.load(open(p))
    rs = json.load(open(job + "/reasoning.json")) if os.path.exists(job + "/reasoning.json") else {}
    print(f"{j['job']}: solved {j['solved']} of {j['trials']} {sorted(t for t, v in j['by_task'].items() if v)}; wall {u['wall_s']:.0f} s, generated {u['generated_tokens']}, "
          f"{u['total_tok_s_wall']} tok/s wall ({u['total_tok_s_busy']} busy); prompt rows {u['prefill_tokens']}, evaluated again {again} = {100 * again / max(1, u['prefill_tokens']):.1f} % of prompt rows; "
          f"rows/step {u['mean_active_batch']}, {u['ms_per_step']} ms/step; solved per GPU-hour {j['solved_per_gpu_hour']} (per GPU-busy hour {u['solved_per_gpu_busy_hour']}); "
          f"stalls {stalls}, appended {app}, compactions by cause {dict(ev)}; reasoning share {rs.get('reasoning_share', float('nan')):.3f}; idle {u['gpu_idle_share']}")
