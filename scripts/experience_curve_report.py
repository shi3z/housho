#!/usr/bin/env python3
"""Learning curve of the experience memory, one row per frozen store.

usage: experience_curve_report.py <experience root> <terminal_bench results dir>
Per store: tasks solved on the development set, generated tokens and seconds per solved task, how often the
agent searched and read the store, whether the records it opened belonged to solved trials, and how many of the
errors met in evaluation were errors the store already held (the same failure again).
"""
import csv, glob, json, os, re, sys

root, tb = sys.argv[1], sys.argv[2]
norm = lambda e: re.sub(r"\s+", " ", re.sub(r"\d+", "N", re.sub(r"(/[\w.\-]+)+", "PATH", e.lower())))[:120]
rows = []
for sdir in sorted(glob.glob(os.path.join(root, "store_[0-9]*")), key=lambda p: int(p.rsplit("_", 1)[1])):
    n = int(sdir.rsplit("_", 1)[1])
    recs = [json.loads(l) for l in open(os.path.join(sdir, "experience.jsonl"))] if os.path.exists(os.path.join(sdir, "experience.jsonl")) else []
    known = {norm(e) for r in recs for e in r.get("errors", [])}
    strategies = {r["id"] for r in recs if r.get("kind") == "strategy"}
    job = os.path.join(tb, f"tb41_dev_E_store{n}")
    row = {"training_tasks": n, "episodes": sum(1 for r in recs if r.get("kind", "episode") == "episode"), "strategies": len(strategies),
           "verified_episodes": sum(1 for r in recs if r.get("outcome") == "verified")}
    trials = []
    for f in sorted(glob.glob(os.path.join(job, "harbor", "*__*", "agent", "housho_session.json"))):
        res = json.load(open(f)).get("result", {})
        try: rew = ((json.load(open(os.path.join(os.path.dirname(os.path.dirname(f)), "result.json"))).get("verifier_result") or {}).get("rewards") or {}).get("reward")
        except Exception: rew = None
        trials.append((res, rew))
    if trials:
        solved = [(r, w) for r, w in trials if (w or 0) >= 1]
        errs = [norm(e) for r, _ in trials for e in r.get("errors", [])]
        opened = [(i, (w or 0) >= 1) for r, w in trials for i in (r.get("exp_reads") or [])]
        row.update({"trials": len(trials), "solved": len(solved), "success_rate": round(len(solved) / len(trials), 3),
                    "generated_tokens_per_solved": round(sum(r.get("generated_tokens", 0) for r, _ in solved) / len(solved)) if solved else None,
                    "seconds_per_solved": round(sum(r.get("wall_s", 0) for r, _ in solved) / len(solved)) if solved else None,
                    "errors_met": len(errs), "errors_already_in_store": sum(1 for e in errs if e in known),
                    "same_failure_rate": round(sum(1 for e in errs if e in known) / len(errs), 3) if errs else None,
                    "searches": sum(r.get("exp_searches", 0) for r, _ in trials), "records_opened": len(opened),
                    "strategies_opened": sum(1 for i, _ in opened if i in strategies),
                    "opened_in_solved_trials": sum(1 for _, ok in opened if ok),
                    "trials_that_opened_a_record": sum(1 for r, _ in trials if r.get("exp_reads")),
                    "solved_among_those": sum(1 for r, w in trials if r.get("exp_reads") and (w or 0) >= 1)})
    rows.append(row)
print(json.dumps(rows, indent=1))
