#!/usr/bin/env python3
"""Per-cell JSON files of coop_bench -> one CSV on stdout (aggregates only, no worker answers)."""
import glob
import json
import sys

cols = ["arm", "common_tokens", "children", "private_tokens", "logical_prompt_tokens", "dedup_ratio", "physical_prefill_tok_s", "logical_prefill_tok_s",
        "physical_decode_tok_s", "logical_decode_tok_s", "prompt_rows_evaluated", "repeated_rows", "common_evaluations", "preload_s", "all_started_s", "ttft_p50_s", "ttft_p95_s",
        "ttft_max_s", "wall_s", "generated", "tok_s_wall", "completed", "success", "errors", "wall_s_per_completed", "wall_s_per_success", "kv_positions_used"]
kv = ["gpu_bytes_in_use", "bytes_saved_by_sharing", "share_ratio"]
cen = ["decode_rows", "rows_sharing", "shared_positions", "sharing_positions", "decode_positions", "same_context"]
print(",".join(cols + [f"{p}_{k}" for p in ("global", "local") for k in kv] + [f"census_{c}" for c in cen] + ["mean_generated_per_worker", "mean_reasoning_tokens"]))
rows = []
for f in glob.glob(sys.argv[1] + "/coop_*.json"):
    j = json.load(open(f))
    r = [j.get(c, "") for c in cols]
    r += [j.get("kv", {}).get(p, {}).get(k, "") for p in ("global", "local") for k in kv]
    r += [j.get("census", {}).get(c, "") for c in cen]
    w = j.get("workers", [])
    r += [sum(x["tokens"] for x in w) / max(1, len(w)), sum(x["reasoning_tokens"] for x in w) / max(1, len(w))]
    rows.append(r)
order = {"independent": 0, "fork": 1, "auto": 2}
for r in sorted(rows, key=lambda r: (r[1], r[3], r[2], order.get(r[0], 9))):
    print(",".join(f"{x:.4g}" if isinstance(x, float) else str(x) for x in r))
