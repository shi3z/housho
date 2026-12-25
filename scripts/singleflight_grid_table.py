#!/usr/bin/env python3
"""SWEEP lines of tests/prefix_wait_test.cpp (slot logs) -> one CSV row per (prefix, n).

  singleflight_grid_table.py log [log ...] > grid.csv
"""
import re
import sys

rows = {}
for path in sys.argv[1:]:
    prefix = None
    for line in open(path, errors="replace"):
        m = re.match(r"=== (harness prefix|prefix (\d+))", line)
        if m:
            prefix = "harness" if m.group(2) is None else int(m.group(2))
            continue
        m = re.search(r"harness prefix: the runtime's system prompt, (\d+) tokens", line)
        if m:
            harness_len = int(m.group(1))
            continue
        m = re.match(r"SWEEP n (\d+) submitted (\d+) \| wait: evaluated (\d+) \(.*? fewer than (\w+) base (\d+)\) waits (\d+) hits (\d+) takeovers (\d+) timeouts (\d+) "
                     r"wait_mean_s ([\d.]+) wait_max_s ([\d.]+) ttft_p50 ([\d.]+) p95 ([\d.]+) max ([\d.]+) wall ([\d.]+) kv_positions_used_live (-?\d+)(.*)", line)
        if m:
            n = int(m.group(1))
            r = rows.setdefault((str(prefix), n), {"prefix": prefix, "n": n})
            r.update(submitted=int(m.group(2)), evaluated=int(m.group(3)), base_kind=m.group(4), base_rows=int(m.group(5)), waits=int(m.group(6)), hits=int(m.group(7)),
                     takeovers=int(m.group(8)), timeouts=int(m.group(9)), ttft_p50=float(m.group(12)), ttft_p95=float(m.group(13)), ttft_max=float(m.group(14)), wall=float(m.group(15)),
                     kv_positions=int(m.group(16)))
            rest = m.group(17)
            b = re.search(r"\| base: ttft_p50 ([\d.]+) p95 ([\d.]+) max ([\d.]+) wall ([\d.]+) kv_positions_used_live (-?\d+) equal_replies (\w+)", rest)
            if b:
                r.update(base_n=n, base_ttft_p50=float(b.group(1)), base_ttft_max=float(b.group(3)), base_wall=float(b.group(4)), base_kv_positions=int(b.group(5)), equal=b.group(6))
            b = re.search(r"\| base of the first (\d+): evaluated (\d+) ttft_p50 ([\d.]+) max ([\d.]+) wall ([\d.]+) equal_replies (\w+)", rest)
            if b:
                r.update(base_n=int(b.group(1)), base_ttft_p50=float(b.group(3)), base_ttft_max=float(b.group(4)), base_wall=float(b.group(5)), equal=b.group(6))
            continue
        m = re.match(r"SWEEP n (\d+) prefix (\d+): evaluations of the common prefix ([\d.]+)", line)
        if m:
            rows.setdefault((str(prefix), int(m.group(1))), {"prefix": prefix, "n": int(m.group(1))}).update(prefix_tokens=int(m.group(2)), prefix_evaluations=float(m.group(3)))
            continue
        m = re.match(r"SWEEP n (\d+) pool (\w+): gpu_bytes_in_use (\S+) pages_shared (\S+) references (\S+) bytes_saved_by_sharing (\S+)", line)
        if m:
            r = rows.setdefault((str(prefix), int(m.group(1))), {"prefix": prefix, "n": int(m.group(1))})
            try:
                use, saved = float(m.group(3)), float(m.group(6))
                r[m.group(2) + "_gb"] = round(use / 1e9, 3)
                r[m.group(2) + "_saved_gb"] = round(saved / 1e9, 3)
                r[m.group(2) + "_share"] = round(saved / (use + saved), 3) if use + saved else 0
            except ValueError:
                pass
# which part of the uncached (switch-off) comparison was run for the cell
for r in rows.values():
    if "base_n" not in r:
        r["uncached_run"] = "none"
    elif r.get("base_wall", 0) >= 119.9 and r.get("equal") == "NO" and r.get("base_rows", 1) == 0:
        r["uncached_run"] = "invalid_deadline"          # the switch-off run passed the test's deadline: no comparison
    elif r["base_n"] == r["n"]:
        r["uncached_run"] = "full"
    else:
        r["uncached_run"] = "first_%d" % r["base_n"]
cols = ["prefix", "prefix_tokens", "n", "uncached_run", "submitted", "evaluated", "prefix_evaluations", "base_kind", "base_rows", "waits", "hits", "takeovers", "timeouts", "ttft_p50", "ttft_p95",
        "ttft_max", "wall", "base_n", "base_ttft_p50", "base_ttft_max", "base_wall", "equal", "kv_positions", "base_kv_positions", "global_gb", "global_saved_gb", "global_share",
        "local_gb", "local_saved_gb", "local_share"]
print(",".join(cols))
for k in sorted(rows, key=lambda k: (rows[k].get("prefix_tokens", 0), k[1])):
    print(",".join(str(rows[k].get(c, "")) for c in cols))
