#!/usr/bin/env python3
"""Per-cell JSON files of coop_bench -> one CSV on stdout (aggregates only, no worker answers)."""
import glob
import json
import sys

cols = ["arm", "common_tokens", "children", "private_tokens", "logical_prompt_tokens", "dedup_ratio", "physical_prefill_tok_s", "logical_prefill_tok_s",
        "physical_decode_tok_s", "logical_decode_tok_s", "prompt_rows_evaluated", "repeated_rows", "common_evaluations", "preload_s", "all_started_s", "ttft_p50_s", "ttft_p95_s",
        "ttft_max_s", "wall_s", "generated", "tok_s_wall", "completed", "success", "errors", "wall_s_per_completed", "wall_s_per_success", "kv_positions_used",
        "generated_per_completed", "prompt_rows_per_completed", "work_rows_per_completed", "wall_ms_per_work_row",
        "done_mean_s", "done_p50_s", "done_p95_s", "own_mean_s", "own_p50_s", "own_p95_s", "driver"]
kv = ["gpu_bytes_in_use", "bytes_saved_by_sharing", "share_ratio"]
cen = ["decode_rows", "rows_sharing", "shared_positions", "sharing_positions", "decode_positions", "same_context"]
print(",".join(cols + [f"{p}_{k}" for p in ("global", "local") for k in kv] + [f"census_{c}" for c in cen] + ["mean_generated_per_worker", "mean_reasoning_tokens"]))
rows = []
for f in glob.glob(sys.argv[1] + "/coop_*.json"):
    j = json.load(open(f))
    if "layout" not in j and j["arm"] == "independent":          # drivers before v20: the independent arm had the assignment first
        j["arm"] = "unaware"
    j.setdefault("driver", "v16-v18")
    if "work_rows_per_completed" not in j and j.get("completed"):
        w = j["prompt_rows_evaluated"] + j["generated"]
        j["generated_per_completed"] = j["generated"] / j["completed"]
        j["prompt_rows_per_completed"] = j["prompt_rows_evaluated"] / j["completed"]
        j["work_rows_per_completed"] = w / j["completed"]
        j["wall_ms_per_work_row"] = 1000.0 * j["wall_s"] / w
    r = [j.get(c, "") for c in cols]
    r += [j.get("kv", {}).get(p, {}).get(k, "") for p in ("global", "local") for k in kv]
    r += [j.get("census", {}).get(c, "") for c in cen]
    w = j.get("workers", [])
    r += [sum(x["tokens"] for x in w) / max(1, len(w)), sum(x["reasoning_tokens"] for x in w) / max(1, len(w))]
    rows.append(r)
order = {"unaware": 0, "independent": 1, "auto": 2, "fork": 3}
for r in sorted(rows, key=lambda r: (r[1], r[3], r[2], order.get(r[0], 9))):
    print(",".join(f"{x:.4g}" if isinstance(x, float) else str(x) for x in r))
