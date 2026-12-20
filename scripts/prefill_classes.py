#!/usr/bin/env python3
"""Every evaluated prompt token of a job in exactly one class (server-side ledger), and the amplification
prefill / generated.

    scripts/prefill_classes.py <out prefix> name=<job dir> [name=<job dir> ...]

Classes: initial prompt; new tool output; new user input (not a separate class in ledger schema 1: these tasks have
one instruction, which is in the initial prompt; runtime notices are in `other`); rebuild after compaction (context
limit and stall together: the ledger of these binaries does not separate the trigger; the number of each trigger
is given); rebuild after KV eviction (no code path re-evaluates after an eviction: pages are copied back; evictions
and restores are listed so that this zero can be checked); thought fork (prompt tokens evaluated in branches and
fork plans, plus re-evaluation at a fork); evaluation probe; thinking strip; memory lookup; other; unclassified.
Missing values stay empty."""
import csv, glob, json, os, sys

def num(x): return float(x) if isinstance(x, (int, float)) else None
rows = []
for arg in sys.argv[2:]:
    name, job = arg.split("=", 1)
    led = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(job, "serve", "ledger", "s*.json")))]
    if not led: print("no ledger in", job); continue
    S = lambda f: sum(v for v in (num(f(l)) for l in led) if v is not None)
    pf = lambda *k: S(lambda l: __import__("functools").reduce(lambda o, key: o.get(key, {}) if isinstance(o, dict) else {}, k, l["prefill"]) or 0)
    # branches: the session's classes include its branches; what branches evaluated is also listed by itself
    br_pre = S(lambda l: sum(b["scheduler"]["conversation"]["prefill_tokens"] for b in l.get("branches", []) if b.get("role") == "branch"))
    stats = {}
    try: stats = json.load(open(os.path.join(job, "stats_after.json")))
    except Exception: pass
    stalls = compactions = None
    ts = glob.glob(os.path.join(job, "harbor", "*", "agent", "housho_session.json"))
    if ts:
        rs = [json.load(open(t)).get("result", {}) for t in ts]
        stalls = sum(r.get("stalls", 0) or 0 for r in rs); compactions = sum(r.get("compactions", 0) or 0 for r in rs)
    gen = S(lambda l: l["generated"]["total"]); tot = pf("total")
    r = dict(run=name, sessions=len(led), generated=gen, prefill_total=tot, prefill_per_generated=round(tot / gen, 2) if gen else "",
             initial=pf("initial"), tool_output=pf("new_information", "tool_output"), memory_lookup=pf("new_information", "memory_lookup"), user_input="",
             rebuild_compaction_and_stall=pf("recomputed", "compaction_rebuild"), compactions=compactions if compactions is not None else "", stall_rebuilds=stalls if stalls is not None else "",
             rebuild_kv_eviction=0, kv_evictions=S(lambda l: l.get("kv", {}).get("evictions", 0) if isinstance(l.get("kv"), dict) else 0),
             fork_recomputed=pf("recomputed", "fork"), fork_plan=pf("fork_plan"), thinking_strip=pf("recomputed", "thinking_strip"), probe=pf("probe"), other=pf("other"), unclassified=pf("unclassified"),
             of_which_in_branches=br_pre, not_evaluated_fork_inherited=pf("not_evaluated", "fork_inherited"), not_evaluated_snapshot=pf("not_evaluated", "snapshot_cached"),
             snapshot_evictions=stats.get("snapshot_evictions", ""), mem_waits=stats.get("mem_waits", ""), mem_defers=stats.get("mem_defers", ""))
    cls = ["initial", "tool_output", "memory_lookup", "rebuild_compaction_and_stall", "fork_recomputed", "fork_plan", "thinking_strip", "probe", "other", "unclassified"]
    r["sum_of_classes"] = sum(r[c] for c in cls); r["new_information_share"] = round((r["initial"] + r["tool_output"] + r["memory_lookup"]) / tot, 3) if tot else ""
    r["recomputed_share"] = round((r["rebuild_compaction_and_stall"] + r["fork_recomputed"] + r["thinking_strip"]) / tot, 3) if tot else ""
    rows.append(r)
if rows:
    with open(sys.argv[1] + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    cols = ["run", "generated", "prefill_total", "prefill_per_generated", "initial", "tool_output", "memory_lookup", "rebuild_compaction_and_stall", "compactions", "stall_rebuilds", "rebuild_kv_eviction",
            "fork_recomputed", "fork_plan", "thinking_strip", "probe", "other", "unclassified", "sum_of_classes", "recomputed_share"]
    fmt = lambda v: f"{v:,.0f}" if isinstance(v, float) and abs(v) >= 10 else str(v)
    with open(sys.argv[1] + ".md", "w") as f:
        f.write("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n")
        for r in rows: f.write("| " + " | ".join(fmt(r[c]) for c in cols) + " |\n")
    print(open(sys.argv[1] + ".md").read())
