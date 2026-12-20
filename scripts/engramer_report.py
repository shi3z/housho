#!/usr/bin/env python3
"""Which experience records each task saw, which the agent opened, and what differed from the run without memory.

usage: engramer_report.py <root> <baseline job> <job> [<job> ...]     (job directories under <root>)
Per condition: solved tasks, generated tokens, records shown / searched / opened. Per task: the records involved,
and the differences in the agent's own behaviour against the baseline (first write, checks run, commands, outcome).
Behaviour comes from the agent's command trace; "solved" from the development task's verifier after the run."""
import csv, glob, json, os, sys
root, base, others = sys.argv[1], sys.argv[2], sys.argv[3:]
def load(job):
    out = {}
    fa = {r["task"]: r for r in csv.DictReader(open(os.path.join(root, job, "failure_analysis.csv")))} if os.path.exists(os.path.join(root, job, "failure_analysis.csv")) else {}
    for p in sorted(glob.glob(os.path.join(root, job, "harbor", "*__*", "result.json"))):
        task = os.path.basename(os.path.dirname(p)).split("__")[0]
        r = json.load(open(p)); rew = ((r.get("verifier_result") or {}).get("rewards") or {}).get("reward")
        s = {}
        sp = os.path.join(os.path.dirname(p), "agent", "housho_session.json")
        if os.path.exists(sp): s = json.load(open(sp)).get("result", {})
        out[task] = {"reward": rew, "gen": s.get("generated_tokens", 0), "shown": s.get("exp_shown", []), "reads": s.get("exp_reads", []),
                     "searches": s.get("exp_searches", 0), "store": s.get("exp_store", ""), "wall": s.get("wall_s", 0), "fa": fa.get(task, {})}
    return out
def kinds(job):
    for p in glob.glob(os.path.join(root, "store_*", "*.json*")): pass
    return {}
B = load(base)
print("| Condition | Tasks | Solved | Generated tokens | Tasks with records shown | Searches | Records opened | Tasks that opened a record | Store digest |\n|---|---|---|---|---|---|---|---|---|")
allc = {base: B, **{j: load(j) for j in others}}
for j, d in allc.items():
    print(f"| {j} | {len(d)} | {sum(1 for t in d.values() if (t['reward'] or 0) >= 1)} | {sum(int(t['gen'] or 0) for t in d.values())} | {sum(1 for t in d.values() if t['shown'])} | "
          f"{sum(int(t['searches'] or 0) for t in d.values())} | {sum(len(t['reads']) for t in d.values())} | {sum(1 for t in d.values() if t['reads'])} | {next((t['store'] for t in d.values() if t['store']), '')[:24]} |")
for j in others:
    d = allc[j]
    print(f"\n### {j} against {base}, task by task\n\n| Task | Solved (baseline -> here) | Records shown | Records opened | First write at (share of time) | Own checks run | Commands | Class of the run |\n|---|---|---|---|---|---|---|---|")
    for t in sorted(d):
        a, b = B.get(t, {"reward": None, "fa": {}}), d[t]
        f = lambda x, k: x["fa"].get(k, "")
        print(f"| {t} | {a['reward']} -> {b['reward']} | {b['shown']} | {b['reads']} | {f(a,'first_write_at')} -> {f(b,'first_write_at')} | {f(a,'check_commands')} -> {f(b,'check_commands')} | "
              f"{f(a,'commands')} -> {f(b,'commands')} | {f(a,'class')} -> {f(b,'class')} |")
