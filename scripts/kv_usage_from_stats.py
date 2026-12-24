#!/usr/bin/env python3
"""KV memory in use per pool from /v1/stats samples (one JSON object per line): mean and peak.

usage: kv_usage_from_stats.py <samples.jsonl>
"""
import json, sys
rows = []
for line in open(sys.argv[1]):
    try: rows.append(json.loads(line))
    except Exception: pass
out = []
for pool in ("global", "local"):
    v = [r["memory"]["kv_pools"][pool]["gpu_bytes_in_use"] for r in rows if pool in r.get("memory", {}).get("kv_pools", {})]
    if v: out.append("%s mean %.2f GiB peak %.2f GiB" % (pool, sum(v) / len(v) / 2**30, max(v) / 2**30))
sv = [sum(r["memory"]["kv_pools"][p].get("bytes_saved_by_sharing", 0) for p in ("global", "local") if p in r["memory"]["kv_pools"]) for r in rows if "kv_pools" in r.get("memory", {})]
live = [r.get("live_contexts", 0) for r in rows]
print("KV in use (%d samples): %s; saved by sharing mean %.2f GiB; live contexts mean %.1f max %d" % (len(rows), "; ".join(out) or "no pool data", (sum(sv) / len(sv) / 2**30) if sv else 0, (sum(live) / len(live)) if live else 0, max(live) if live else 0))
for k in ("prefix_waits", "prefix_wait_hits", "prefix_wait_takeovers", "prefix_wait_timeouts", "prefix_wait_max_s", "mem_defers", "mem_waits"):
    if rows and k in rows[-1]: print("  %s %s" % (k, rows[-1][k]))
