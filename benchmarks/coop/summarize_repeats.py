#!/usr/bin/env python3
"""Repeated cooperative measurements: <raw dir>/rep*/coop_*.json (+ gpu_*.csv) -> CSV on stdout.
One row per condition and arm: mean, min, max over the repetitions (aggregates only)."""
import glob
import json
import os
import sys

metrics = ["wall_s", "wall_s_per_completed", "all_started_s", "done_mean_s", "done_p50_s", "done_p95_s", "own_mean_s", "own_p50_s", "own_p95_s",
           "prompt_rows_evaluated", "generated", "generated_per_completed", "work_rows_per_completed", "wall_ms_per_work_row", "tok_s_wall", "dedup_ratio"]
gpu = ["temp_start_c", "temp_max_c", "clock_min_mhz", "clock_mean_mhz", "power_mean_w", "power_max_w"]
cells = {}
for f in glob.glob(sys.argv[1] + "/rep*/coop_*.json"):
    j = json.load(open(f))
    g = os.path.join(os.path.dirname(f), "gpu_%s_%d_%d_%d.csv" % (j["arm"], j["common_tokens"], j["children"], j["private_tokens"]))
    if os.path.exists(g):
        rows = [[x.strip() for x in l.split(",")] for l in open(g) if l.count(",") >= 5]
        load = [r for r in rows if float(r[4]) >= 50] or rows
        t, ck, p = [float(r[1]) for r in load], [float(r[2]) for r in load], [float(r[3]) for r in load]
        j.update(temp_start_c=float(rows[0][1]), temp_max_c=max(t), clock_min_mhz=min(ck), clock_mean_mhz=sum(ck) / len(ck), power_mean_w=sum(p) / len(p), power_max_w=max(p))
        j["throttle"] = sorted(set(r[5] for r in load))
    cells.setdefault((j["common_tokens"], j["children"], j["private_tokens"], j["arm"]), []).append(j)
order = {"independent": 0, "auto": 1, "fork": 2}
print("common_tokens,children,private_tokens,arm,repetitions,completed_min,success_min,errors_max," +
      ",".join("%s_mean,%s_min,%s_max" % (m, m, m) for m in metrics + gpu) + ",throttle_reasons")
for k in sorted(cells, key=lambda k: (k[0], k[2], k[1], order.get(k[3], 9))):
    js = cells[k]
    out = list(k) + [len(js), min(j["completed"] for j in js), min(j["success"] for j in js), max(j["errors"] for j in js)]
    for m in metrics + gpu:
        v = [float(j[m]) for j in js if m in j]
        out += ["%.4g" % (sum(v) / len(v)), "%.4g" % min(v), "%.4g" % max(v)] if v else ["", "", ""]
    out.append(" ".join(sorted(set(x for j in js for x in j.get("throttle", [])))))
    print(",".join(str(x) for x in out))
