#!/usr/bin/env python3
"""Logical and physical throughput of real-agent runs as separate named columns (never mixed).

  throughput_columns.py <job dir> [<job dir> ...]          CSV on stdout, one row per run

Read from stats_before.json / stats_after.json (the server's /v1/stats around the run) and summary.json:

  wall_s                    server busy + idle time between the two samples (uptime difference)
  physical_prefill_tok_s    prompt rows the GPU evaluated / wall
  logical_prefill_tok_s     prompt tokens made available to agents (evaluated + served by a snapshot or a fork) / wall
  physical_decode_tok_s     generated tokens / wall  = wall-clock real-agent tok/s (generated tokens only)
  logical_decode_tok_s      the same number: no same-state forward sharing exists in these builds
  dedup_ratio               prompt tokens served by sharing / logical prompt tokens
  prefix_constructions      snapshots built (snapshot misses: a context evaluated the declared prefix itself)
  prefix_reuses             contexts served by a snapshot
  prefix_waits/hits         contexts that waited for a construction in flight / were then served by it (single flight)
  first_start_s             not in these files (start-up time is in the per-trial Harbor timing); left empty
  kv_saved_gb_<pool>        K/V bytes not allocated because pages are shared, at the END of the run (the 30 s samples
                            in <job>_stats.jsonl give mean and peak)
  kv_share_<pool>           saved / (in use + saved) at the end of the run
  kv_bytes_read_saved       not measured: attention reads every page a row references whether or not the page is
                            shared; a saving needs the shared-prefix attention kernel of branch muse-spa (0 today)
  solved, solved_per_gpu_hour  from summary.json (development measurements, not official scores)
"""
import json
import os
import sys

cols = ["job", "wall_s", "physical_prefill_tok_s", "logical_prefill_tok_s", "physical_decode_tok_s", "logical_decode_tok_s", "dedup_ratio", "prompt_rows_evaluated",
        "prompt_tokens_shared", "generated_tokens", "prefix_constructions", "prefix_reuses", "prefix_waits", "prefix_wait_hits", "first_start_s", "kv_saved_gb_global",
        "kv_share_global", "kv_saved_gb_local", "kv_share_local", "kv_bytes_read_saved", "solved", "trials", "solved_per_gpu_hour"]
print(",".join(cols))
for d in sys.argv[1:]:
    try:
        a, b = json.load(open(os.path.join(d, "stats_after.json"))), json.load(open(os.path.join(d, "stats_before.json")))
    except (OSError, ValueError) as e:
        print(f"{os.path.basename(d.rstrip('/'))},missing: {e}")
        continue
    s = json.load(open(os.path.join(d, "summary.json"))) if os.path.exists(os.path.join(d, "summary.json")) else {}

    def diff(k):
        return (a.get(k) or 0) - (b.get(k) or 0)

    wall = diff("uptime_s") or (diff("busy_s") + diff("idle_s"))
    rows, shared, gen = diff("prefill_tokens"), diff("cached_tokens"), diff("decode_tokens") or diff("generated_tokens")
    r = {"job": os.path.basename(d.rstrip("/")), "wall_s": round(wall, 1), "prompt_rows_evaluated": rows, "prompt_tokens_shared": shared, "generated_tokens": gen,
         "prefix_constructions": diff("snapshot_misses"), "prefix_reuses": diff("snapshot_hits"), "prefix_waits": diff("prefix_waits"), "prefix_wait_hits": diff("prefix_wait_hits"),
         "first_start_s": "", "kv_bytes_read_saved": "not measured", "solved": s.get("solved", ""), "trials": s.get("trials", ""), "solved_per_gpu_hour": s.get("solved_per_gpu_hour", "")}
    if wall > 0:
        r.update(physical_prefill_tok_s=round(rows / wall, 1), logical_prefill_tok_s=round((rows + shared) / wall, 1), physical_decode_tok_s=round(gen / wall, 1),
                 logical_decode_tok_s=round(gen / wall, 1))
    if rows + shared > 0:
        r["dedup_ratio"] = round(shared / (rows + shared), 4)
    pools = (a.get("memory") or {}).get("kv_pools") or {}
    for p in ("global", "local"):
        q = pools.get(p)
        if isinstance(q, dict):
            use, saved = q.get("gpu_bytes_in_use", 0), q.get("bytes_saved_by_sharing", 0)
            r[f"kv_saved_gb_{p}"] = round(saved / 1e9, 3)
            r[f"kv_share_{p}"] = round(saved / (use + saved), 3) if use + saved else 0
    print(",".join(str(r.get(c, "")) for c in cols))
