#!/usr/bin/env python3
"""Calibration of the single agent (docs/test-time-scaling-protocol.md, addendum 3, C2): from the slot(s) of arm 1 on
the calibration set, the solved count at each budget of the grid and the rule's choice of W*, T*, G*.

    scripts/tts_calibrate.py [results/tts/gpu] [results/tts/pre/calibration.json]

Reads only the slot records and trial summaries (reward from Harbor's result.json via summarize_harbor_job.py; the
arm's own session records). Cutting arm 1 at a smaller budget is exact for wall clock (the agent is not told its
budget): solved within w = solved AND the session ended by w. A missing reward is missing, never 0."""
import csv, glob, json, os, statistics, sys

gpu = sys.argv[1] if len(sys.argv) > 1 else "results/tts/gpu"
out = sys.argv[2] if len(sys.argv) > 2 else "results/tts/pre/calibration.json"
GRID = (1100, 1400, 1700)
rows = []
for d in sorted(glob.glob(os.path.join(gpu, "tts_C*_arm1"))):
    try:
        slot = json.load(open(os.path.join(d, "slot.json"))); trials = list(csv.DictReader(open(os.path.join(d, "trials.csv"))))
    except Exception as e:
        print("skipped", d, e); continue
    rec = {t["trial"]: t for t in slot["trials"]}
    for r in trials:
        t = rec.get(r["trial"]) or {}
        s = (t.get("sessions") or [{}])[0]
        rows.append({"slot": slot["slot"], "seed": slot["seed"], "task": r["task"], "reward": None if r["reward"] in ("", None) else float(r["reward"]),
                     "wall_s": s.get("wall_s"), "generated": s.get("generated_tokens"), "gpu_s": s.get("gpu_row_share_s"), "prompt_rows": s.get("prompt_rows"),
                     "status": s.get("status"), "exception": r.get("exception") or ""})
if not rows: sys.exit("no calibration slot found")
n = len(rows); missing = [r for r in rows if r["reward"] is None]
def solved_within(w): return [r for r in rows if r["reward"] == 1.0 and r["wall_s"] is not None and r["wall_s"] <= w]
grid = {w: len(solved_within(w)) for w in GRID}
lo, hi = n / 3 - 1e-9, 2 * n / 3 + 1e-9                       # 2 to 4 of 6
band = [w for w in GRID if lo <= grid[w] <= hi]
if band:
    w_star = sorted(band, key=lambda w: (abs(grid[w] - n / 2), -w))[0]; why = "in the band; nearest to half, ties to the larger budget"
elif all(grid[w] > hi for w in GRID):
    w_star, why = GRID[0], "above the band at every grid value: smallest budget, ceiling stated"
else:
    w_star, why = None, "below the band at the largest budget: no comparison slot is queued by the rule"
res = {"schema": "housho-tts-calibration-1", "note": "PRELIMINARY, development tasks (pilot set), single agent", "trials": n, "missing_rewards": len(missing), "grid_solved": grid,
       "solved_total": sum(r["reward"] == 1.0 for r in rows), "w_star": w_star, "rule": why, "rows": rows}
if w_star:
    # what arm 1 had used by W*: a session that ended earlier used what it used; one still running is scaled by time (ARITHMETIC)
    def at(r, k): return None if r[k] is None or not r["wall_s"] else r[k] * min(1.0, w_star / r["wall_s"])
    tok = [at(r, "generated") for r in rows if at(r, "generated") is not None]; g = [at(r, "gpu_s") for r in rows if at(r, "gpu_s") is not None]
    res["t_star"] = int(statistics.median(tok) // 500 * 500) if tok else None
    res["g_star"] = int(statistics.median(g) // 10 * 10) if g else None
    res["solved_within_t_star"] = sum(1 for r in rows if r["reward"] == 1.0 and r["wall_s"] <= w_star and (r["generated"] or 0) <= (res["t_star"] or 0))
    res["solved_within_g_star"] = sum(1 for r in rows if r["reward"] == 1.0 and r["wall_s"] <= w_star and (r["gpu_s"] or 0) <= (res["g_star"] or 0))
os.makedirs(os.path.dirname(out), exist_ok=True)
json.dump(res, open(out, "w"), indent=1)
for r in rows: print(f"  {r['slot']:18s} {r['task']:26s} reward {'MISSING' if r['reward'] is None else r['reward']} wall {r['wall_s']} generated {r['generated']} gpu_s {r['gpu_s']} rows {r['prompt_rows']} {r['status']} {r['exception']}")
print(json.dumps({k: v for k, v in res.items() if k != "rows"}))
