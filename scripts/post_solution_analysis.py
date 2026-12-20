#!/usr/bin/env python3
"""What an agent did after the last time it changed anything in its workspace, from its own command history.

usage: post_solution_analysis.py <job dir> [workspace, default /app] -> <job dir>/post_solution.{md,csv}
Sources: the session's command trace (serve/s*/session.json, or agent/housho_session.json of a trial) and, when the
server kept one, the per-turn records (serve/ledger/<session>.turns.jsonl). No verifier output is read, and nothing
here is available to a running agent.

A command counts as changing the workspace if it is one of the runtime's file writes, or a shell command that
redirects into, copies to, moves to, removes or edits in place a path under the workspace. Commands that only write
under /tmp do not count. That is a rule about commands, not about correctness: the time of the last change is the
earliest moment from which the final workspace existed, not proof that an earlier state would have passed.
Tokens after that moment are exact when per-turn records exist; otherwise they are estimated from the share of
model time after it (marked "est.")."""
import csv, glob, json, os, re, sys
job = sys.argv[1].rstrip("/"); ws = (sys.argv[2] if len(sys.argv) > 2 else "/app").rstrip("/")
W = re.escape(ws)
CHANGE = [re.compile(r":\s*>\s*'" + W + r"/"),                                  # the runtime's write_file / edit_file
          re.compile(r">>?\s*['\"]?" + W + r"/"), re.compile(r"\btee\s+(-a\s+)?['\"]?" + W + r"/"),
          re.compile(r"\b(cp|mv|install)\b[^|;&]*\s['\"]?" + W + r"/[^\s'\"]*['\"]?\s*($|[;&|)])"),
          re.compile(r"\b(sed\s+-i|rm|patch|git\s+(apply|checkout|commit))\b[^|;&]*" + W + r"/")]
def changes(cmd):
    if any(p.search(cmd) for p in CHANGE): return True
    # relative redirect after cd into the workspace (and not into another directory afterwards)
    m = re.match(r"\s*cd\s+['\"]?" + W + r"['\"]?\s*(&&|;)", cmd)
    return bool(m and re.search(r"[^2&]>>?\s*[A-Za-z0-9_.][^\s/]*(\s|$)", cmd[m.end():]) and not re.search(r"\bcd\s+/", cmd[m.end():]))
labels = {}
try:
    for r in csv.DictReader(open(os.path.join(job, "recovered_costs.csv"))): labels[r["session"]] = r
except Exception: pass
# Server-side ledger: the task a session was labelled with when it was opened. Reward: the official result, joined
# here after the run from trials.csv (never available to the agent).
rewards = {}
try:
    for r in csv.DictReader(open(os.path.join(job, "trials.csv"))): rewards[r["task"]] = r.get("reward", "")
except Exception: pass
for lp in glob.glob(os.path.join(job, "serve", "ledger", "s*.json")):
    if lp.endswith(".turns.jsonl"): continue
    try: l = json.load(open(lp))
    except Exception: continue
    if l.get("task_id") and l.get("session_id") not in labels:
        labels[l["session_id"]] = {"task": l["task_id"], "reward": rewards.get(l["task_id"], "")}
rows = []
for p in sorted(glob.glob(os.path.join(job, "serve", "s*", "session.json")), key=lambda p: int(re.search(r"/s(\d+)/", p).group(1))):
    s = json.load(open(p)); sid = s["id"]; r = s.get("result", {}); tr = s.get("trace", [])
    if not tr: continue
    wall = r.get("wall_s") or (tr[-1]["t"] + tr[-1]["dur_s"])
    ch = [x for x in tr if changes(x["command"])]
    t_last = (ch[-1]["t"] + ch[-1]["dur_s"]) if ch else None
    after = [x for x in tr if t_last is not None and x["t"] >= t_last]
    exec_after = sum(x["dur_s"] for x in after); exec_all = sum(x["dur_s"] for x in tr)
    llm_all = max(1e-9, wall - exec_all); llm_after = max(0.0, (wall - t_last) - exec_after) if t_last is not None else None
    gen = r.get("generated_tokens"); tok_after = None; exact = False
    tp = os.path.join(job, "serve", "ledger", sid + ".turns.jsonl")
    if t_last is not None and os.path.exists(tp):
        turns = [json.loads(l) for l in open(tp) if l.strip()]
        tok_after = sum(t["generated"] for t in turns if t["t_s"] > t_last); gen = sum(t["generated"] for t in turns); exact = True
    elif t_last is not None and gen:
        tok_after = round(gen * llm_after / llm_all)
    lab = labels.get(sid, {})
    rows.append({"session": sid, "task": lab.get("task", ""), "reward": lab.get("reward", ""), "status": r.get("status", ""), "wall_s": round(wall),
                 "commands": len(tr), "changing_commands": len(ch), "last_change_s": None if t_last is None else round(t_last),
                 "share_of_wall_after": None if t_last is None else round(1 - t_last / wall, 3), "commands_after": len(after),
                 "model_time_after_s": None if llm_after is None else round(llm_after), "generated_tokens": gen,
                 "generated_after": tok_after, "generated_after_is": "" if tok_after is None else ("exact" if exact else "est."),
                 "last_change_command": "" if not ch else " ".join(ch[-1]["command"].split())[:160]})
with open(os.path.join(job, "post_solution.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
L = ["| Task | Reward | Ended | Wall (s) | Last workspace change (s) | Share of wall after it | Commands after it | Model time after it (s) | Generated tokens after it | of |",
     "|---|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    L.append(f"| {r['task'] or r['session']} | {r['reward']} | {r['status']} | {r['wall_s']} | {r['last_change_s']} | {r['share_of_wall_after']} | {r['commands_after']} | "
             f"{r['model_time_after_s']} | {r['generated_after']} {r['generated_after_is']} | {r['generated_tokens']} |")
open(os.path.join(job, "post_solution.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
