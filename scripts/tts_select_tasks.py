#!/usr/bin/env python3
"""Task sets of the test-time scaling evaluation (docs/test-time-scaling-protocol.md), by a rule fixed before any run.

    scripts/tts_select_tasks.py [--tasks DIR] [--check benchmarks/terminal_bench/tts_sets.json] [--write FILE]

Reads ONLY `task.toml` (metadata) and the size of `instruction.md` of every task. It never opens `tests/`, `solution/`
or `environment/` of a task, and no result of any earlier run.

Rule (version housho-tts-sets-v1):
  1. pool = every directory of DIR that has a task.toml.
  2. excluded, by declared metadata only, each with its reason:
       environment.gpus > 0                 the one GPU is the model server's: the task's resources cannot be given
       environment.mcp_servers not empty    the adapter gives the agent no MCP client
       environment.healthcheck declared     a service runs from the start: copies of the environment cannot be made
                                            (branch sandboxes do not copy running state), so arms B and D could only fall back
       environment.cpus > 12                more than half of the host's 24 cores for one task at 4 concurrent tasks
       the 8 pilot tasks that were used to tune the runtime (they are not in this directory; the rule is kept anyway)
  3. difficulty = the task's own declared `metadata.expert_time_estimate_hours`: short (<= 2 h), medium (> 2 h, <= 5 h),
     long (> 5 h). The directory declares no other difficulty, and every task has the same agent time limit.
  4. inside a stratum the tasks are ordered by sha256("housho-tts-sets-v1:" + name).
  5. development set: the tasks of the earlier `smoke` subset (benchmarks/terminal_bench/subsets.json: they were run
     repeatedly during development) that are in the pool, plus, per stratum, the first tasks of the order until the
     stratum has given 3 (so 9 in all, or more if smoke tasks pile up in one stratum).
  6. evaluation set: everything else in the pool. E24 = per stratum the first 8 of the order among the evaluation
     tasks (the part that is run first when GPU time is short); the full evaluation set is E.
"""
import argparse, hashlib, json, os, sys, tomllib

VERSION = "housho-tts-sets-v1"
PILOT = ["large-scale-text-editing", "mailman", "qemu-startup", "dna-assembly", "install-windows-3.11", "rstan-to-pystan", "custom-memory-heap-crash", "fix-ocaml-gc"]
STRATA = ["short", "medium", "long"]


def stratum(h):
    return "short" if h <= 2 else "medium" if h <= 5 else "long"


def build(tasks_dir, smoke):
    rows, excluded = [], {}
    for name in sorted(os.listdir(tasks_dir)):
        p = os.path.join(tasks_dir, name, "task.toml")
        if not os.path.isfile(p):
            continue
        d = tomllib.load(open(p, "rb"))
        e, m = d.get("environment", {}), d.get("metadata", {})
        ins = os.path.join(tasks_dir, name, "instruction.md")
        row = {"task": name, "expert_hours": float(m.get("expert_time_estimate_hours", 0) or 0), "category": m.get("category"),
               "agent_timeout_sec": d.get("agent", {}).get("timeout_sec"), "verifier_timeout_sec": d.get("verifier", {}).get("timeout_sec"),
               "cpus": e.get("cpus"), "memory_mb": e.get("memory_mb"), "instruction_bytes": os.path.getsize(ins) if os.path.isfile(ins) else None}
        why = ("gpus > 0" if (e.get("gpus") or 0) > 0 else "mcp_servers" if e.get("mcp_servers") else "healthcheck (running state from the start)" if e.get("healthcheck")
               else "cpus > 12" if (e.get("cpus") or 0) > 12 else "pilot task" if name in PILOT else None)
        if why:
            excluded[name] = why
            continue
        row["stratum"] = stratum(row["expert_hours"])
        row["order"] = hashlib.sha256(f"{VERSION}:{name}".encode()).hexdigest()
        rows.append(row)
    dev, ev, e24 = [], [], []
    for s in STRATA:
        rs = sorted((r for r in rows if r["stratum"] == s), key=lambda r: r["order"])
        d = [r for r in rs if r["task"] in smoke]
        for r in rs:
            if len(d) >= 3:
                break
            if r not in d:
                d.append(r)
        rest = [r for r in rs if r not in d]
        dev += [r["task"] for r in d]
        ev += [r["task"] for r in rest]
        e24 += [r["task"] for r in rest[:8]]
    for r in rows:
        r["set"] = "development" if r["task"] in dev else "evaluation"
        del r["order"]
    return {"version": VERSION, "rule": "scripts/tts_select_tasks.py (docstring)", "tasks_dir": tasks_dir, "n_pool": len(rows), "excluded": excluded,
            "pilot_tasks_never_used_for_evaluation": PILOT, "strata": {s: {"development": [t for t in dev if next(r for r in rows if r["task"] == t)["stratum"] == s],
                                                                          "evaluation": [t for t in ev if next(r for r in rows if r["task"] == t)["stratum"] == s]} for s in STRATA},
            "development": dev, "evaluation": ev, "evaluation_first24": e24, "tasks": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default=os.path.expanduser("~/git/housho-ext/terminal-bench-4.1.0/tasks"))
    ap.add_argument("--subsets", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "benchmarks", "terminal_bench", "subsets.json"))
    ap.add_argument("--write")
    ap.add_argument("--check", help="fail unless this file holds exactly the sets the rule gives now")
    a = ap.parse_args()
    out = build(a.tasks, set(json.load(open(a.subsets))["smoke"]))
    assert not set(out["development"]) & set(out["evaluation"]) and not set(PILOT) & set(out["evaluation"])
    if a.check:
        old = json.load(open(a.check))
        same = all(old[k] == out[k] for k in ("version", "development", "evaluation", "evaluation_first24", "excluded"))
        print("tts sets:", "unchanged" if same else "DIFFERENT from " + a.check)
        return 0 if same else 1
    if a.write:
        json.dump(out, open(a.write, "w"), indent=1)
    for s in STRATA:
        print(f"{s:7s} development {len(out['strata'][s]['development'])}: {' '.join(out['strata'][s]['development'])}")
        print(f"{'':7s} evaluation  {len(out['strata'][s]['evaluation'])}: {' '.join(out['strata'][s]['evaluation'])}")
    print(f"pool {out['n_pool']}, development {len(out['development'])}, evaluation {len(out['evaluation'])} (first24: {len(out['evaluation_first24'])}), excluded {len(out['excluded'])}: {out['excluded']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
