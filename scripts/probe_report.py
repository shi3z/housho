#!/usr/bin/env python3
"""Cost and decisions of the productivity probe, per task, beside the task's outcome.
usage: probe_report.py <job dir> [<job dir> ...]     writes <job dir>/probe_report.{csv,md}
Cost: generated tokens of the probes, their prompt tokens, time of the probe's generation (question evaluated and
answer decoded, as scheduled among the other contexts) and of the state copy (fork and release), as shares of the
task's totals. Decisions: checks that let thinking continue, raised the bound, or closed it, by reason.
The outcome (solved) is read from the verifier's result after the run; it is never an input to a probe."""
import csv, glob, json, os, sys
def corr(x, y):
    n = len(x)
    if n < 3: return None
    mx, my = sum(x) / n, sum(y) / n
    sx, sy = sum((a - mx) ** 2 for a in x) ** 0.5, sum((b - my) ** 2 for b in y) ** 0.5
    return round(sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sx * sy), 2) if sx > 0 and sy > 0 else None
for job in sys.argv[1:]:
    rows = []
    for p in sorted(glob.glob(os.path.join(job, "harbor", "*__*", "agent", "housho_session.json"))):
        r = json.load(open(p)).get("result", {})
        rj = os.path.join(os.path.dirname(os.path.dirname(p)), "result.json")
        rew = ((json.load(open(rj)).get("verifier_result") or {}).get("rewards") or {}).get("reward") if os.path.exists(rj) else None
        g = lambda k: float(r.get(k) or 0)
        n = g("probes"); closes = g("probe_closes_ready") + g("probe_closes_regress") + g("probe_closes_stale")
        gen, wall, llm = g("generated_tokens") or 1, g("wall_s") or 1, g("llm_s") or 1
        rows.append({"task": os.path.basename(os.path.dirname(os.path.dirname(p))).rsplit("__", 1)[0], "solved": None if rew is None else int(rew >= 1),
                     "probes": int(n), "unreadable": int(g("probes_unreadable")), "checks_without_probe": int(g("probe_skipped")),
                     "continued": int(g("probe_continues")), "raised_bound": int(g("probe_raises")), "closed_action_ready": int(g("probe_closes_ready")),
                     "closed_rejected_idea": int(g("probe_closes_regress")), "closed_stale": int(g("probe_closes_stale")), "kept_despite_ngram": int(g("probe_kept")),
                     "probe_generated_tokens": int(g("probe_tokens")), "probe_prompt_tokens": int(g("probe_prompt_tokens")),
                     "probe_share_of_generated": round(g("probe_tokens") / gen, 4), "probe_gen_s": round(g("probe_gen_s"), 1), "state_copy_s": round(g("probe_fork_s"), 3),
                     "probe_share_of_wall": round((g("probe_gen_s") + g("probe_fork_s")) / wall, 4), "probe_share_of_model_time": round((g("probe_gen_s") + g("probe_fork_s")) / llm, 4),
                     "close_rate": round(closes / n, 3) if n else None, "continue_rate": round(g("probe_continues") / n, 3) if n else None,
                     "think_tokens": int(g("think_tokens")), "generated_tokens": int(gen), "wall_s": round(wall)})
    if not rows: continue
    keys = list(rows[0])
    with open(os.path.join(job, "probe_report.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
    known = [r for r in rows if r["solved"] is not None and r["probes"] > 0]
    lines = ["| Quantity | " + " | ".join(r["task"] for r in rows) + " |", "|---|" + "---|" * len(rows)]
    for k in keys[1:]: lines.append(f"| {k} | " + " | ".join(str(r[k]) for r in rows) + " |")
    lines.append(f"\nTasks with probes and a verified outcome: {len(known)}. Correlation with solved (Pearson on 0/1, descriptive only at this size):")
    for k in ("close_rate", "continue_rate", "closed_action_ready", "closed_stale", "raised_bound", "probes"):
        xs = [float(r[k] or 0) for r in known]
        lines.append(f"- {k}: {corr(xs, [float(r['solved']) for r in known])}")
    open(os.path.join(job, "probe_report.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
