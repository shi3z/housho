#!/usr/bin/env python3
"""Summarise a housho-serve telemetry.csv: temperature, clock, power, throttle reasons and tokens per second.

usage: telemetry_summary.py <telemetry.csv> [out.json]
Samples with tok_s == 0 (nothing generating) are left out of the "busy" figures.
"""
import csv, json, sys
from collections import Counter

rows = list(csv.DictReader(open(sys.argv[1])))
# The server is stopped while it samples: a last line cut short (a missing field, or a time that does not continue the
# series) is not a sample. Without this the run's duration was read from the cut number (pilot_D_2: "36" for 3619 s).
if rows and (None in rows[-1].values() or (len(rows) > 1 and float(rows[-1]["t_s"] or 0) < float(rows[-2]["t_s"] or 0))):
    rows.pop()
f = lambda r, k: float(r[k] or 0)
busy = [r for r in rows if f(r, "tok_s") > 0]
def mean(rs, k): return round(sum(f(r, k) for r in rs) / len(rs), 2) if rs else None
dt = (f(rows[-1], "t_s") - f(rows[0], "t_s")) / max(1, len(rows) - 1) if len(rows) > 1 else 0
thr = Counter(r["throttle"] for r in busy)
by = {}
for name in thr:
    rs = [r for r in busy if r["throttle"] == name]
    by[name] = {"share": round(len(rs) / len(busy), 3), "tok_s": mean(rs, "tok_s"), "sm_clock_mhz": mean(rs, "sm_clock_mhz"),
                "power_w": mean(rs, "power_w"), "temp_c": mean(rs, "temp_c")}
out = {"samples": len(rows), "sample_interval_s": round(dt, 3), "duration_s": round(f(rows[-1], "t_s"), 1) if rows else 0,
       "busy_share": round(len(busy) / max(1, len(rows)), 3),
       "busy": {"tok_s": mean(busy, "tok_s"), "temp_c": mean(busy, "temp_c"), "temp_c_max": max((f(r, "temp_c") for r in busy), default=None),
                "sm_clock_mhz": mean(busy, "sm_clock_mhz"), "power_w": mean(busy, "power_w"), "gpu_util": mean(busy, "gpu_util")},
       "energy_wh": round(sum(f(r, "power_w") for r in rows) * dt / 3600, 1),
       "vram_process_mib_max": max((f(r, "vram_process_mib") for r in rows), default=None),
       "by_throttle_reason": by}
s = json.dumps(out, indent=1)
print(s)
if len(sys.argv) > 2: open(sys.argv[2], "w").write(s + "\n")
