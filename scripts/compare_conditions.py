#!/usr/bin/env python3
"""Conditions of one results directory side by side, from the server-side ledger and the official results.

usage: compare_conditions.py <results dir> <out prefix> name=jobdir[,jobdir...] ...
       e.g. compare_conditions.py results/.../dev_ladder_ledger docs/figures/sweep D=pilot_D_1,pilot_D_2 DYN=pilot_think_DYN
Writes <out prefix>_conditions.csv (one row per run), <out prefix>_tasks.csv (one row per run and task),
<out prefix>.md and <out prefix>.png.

Sources: trials.csv (reward and exception from the harness, token classes from the ledger), serve/ledger/*.json
(branches), serve/s*/session.json (fork counters), telemetry_summary.json (wall time of the run on the one GPU).
A value that is not known stays empty; it is never counted as zero. Nothing here counts a task as solved within a
budget smaller than the one the run had."""
import csv, glob, json, os, sys
root, prefix = sys.argv[1].rstrip("/"), sys.argv[2]
conds = [(a.split("=")[0], a.split("=")[1].split(",")) for a in sys.argv[3:]]
def fl(r, k):
    v = r.get(k)
    return float(v) if v not in (None, "") else None
def tot(rows, k):
    v = [fl(r, k) for r in rows]
    return None if any(x is None for x in v) else sum(v)
runs, taskrows = [], []
for name, jobs in conds:
    for job in jobs:
        d = os.path.join(root, job)
        if not os.path.exists(os.path.join(d, "trials.csv")): continue
        T = list(csv.DictReader(open(os.path.join(d, "trials.csv"))))
        tel = json.load(open(os.path.join(d, "telemetry_summary.json"))) if os.path.exists(os.path.join(d, "telemetry_summary.json")) else {}
        led = {}
        for p in glob.glob(os.path.join(d, "serve", "ledger", "s*.json")):
            l = json.load(open(p)); led[l.get("task_id")] = l
        ses = {}
        for p in glob.glob(os.path.join(d, "serve", "s*", "session.json")):
            s = json.load(open(p))
            for t, l in led.items():
                if l["session_id"] == s["id"]: ses[t] = s.get("result", {})
        n = len(T); solved = sum(1 for r in T if fl(r, "reward") == 1.0)
        timeouts = sum(1 for r in T if "Timeout" in (r.get("exception") or ""))
        other_err = sum(1 for r in T if (r.get("exception") or "") and "Timeout" not in r["exception"])
        ended_self = sum(1 for r in T if (led.get(r["task"], {}).get("status") or "").startswith("done"))
        gen, think, pre = tot(T, "led_generated"), tot(T, "led_thinking"), tot(T, "led_prefill")
        re_c, re_s, re_f = tot(T, "led_pf_re_compaction"), tot(T, "led_pf_re_strip"), tot(T, "led_pf_re_fork")
        re_all = None if None in (re_c, re_s, re_f) else re_c + re_s + re_f
        forks = branches = fin_forks = state_adopt = inherited = 0; fork_gen = tot(T, "led_fork_generated"); fork_pre = tot(T, "led_fork_prefill")
        for t, l in led.items():
            lead_end = max((b.get("t_end_s") or 0) for b in l["branches"]) if l["branches"] else 0
            starts = {}
            for b in l["branches"]:
                if b["role"] == "branch":
                    branches += 1
                    k = round(b["t_start_s"])            # branches of one fork start together; a restarted branch starts later and counts with its fork below
                    starts.setdefault(k, []).append(b)
                c = b.get("counters") or {}
                forks += c.get("thought_forks") or 0
            inherited += l["thought_fork"].get("fork_inherited_tokens", 0)
            r = ses.get(t, {})
            state_adopt += r.get("branch_state_adopted", 0) or 0
            # a fork was still open when the session ended if a branch ended with the session, cancelled
            open_end = any(b["role"] == "branch" and (b.get("counters") or {}).get("status") == "cancelled" and abs((b.get("t_end_s") or 0) - lead_end) < 1.0 for b in l["branches"])
            nf = sum((b.get("counters") or {}).get("thought_forks") or 0 for b in l["branches"])
            fin_forks += nf - (1 if open_end and nf else 0)
        # GPU time of the run: from the first session's creation to the last session's end. The official verifier
        # runs after that with the GPU idle (up to 700 s in one run), so the telemetry's duration is not used.
        cr = [l.get("created_unix_ms") for l in led.values() if l.get("created_unix_ms")]; en = [l.get("ended_unix_ms") for l in led.values() if l.get("ended_unix_ms")]
        wall = (max(en) - min(cr)) / 1000.0 if cr and len(en) == len(led) else None; gpu_h = wall / 3600.0 if wall else None
        row = {"condition": name, "run": job, "tasks": n, "solved": solved, "success_rate": round(solved / n, 3), "timeouts": timeouts, "timeout_rate": round(timeouts / n, 3),
               "other_errors": other_err, "ended_by_itself": ended_self, "ended_by_itself_rate": round(ended_self / n, 3),
               "generated_all": gen, "generated_per_solved": round(gen / solved) if gen and solved else "",
               "agents_wall_s": round(wall, 1) if wall else None, "run_with_verifier_s": tel.get("duration_s"), "solved_per_gpu_hour": round(solved / gpu_h, 2) if gpu_h else "",
               "thinking": think, "thinking_share": round(think / gen, 3) if gen and think is not None else "",
               "prefill_all": pre, "re_prefill": re_all, "re_prefill_compaction": re_c, "re_prefill_strip": re_s, "re_prefill_fork": re_f,
               "re_prefill_share": round(re_all / pre, 3) if pre and re_all is not None else "",
               "thought_forks": forks, "forks_finished": fin_forks, "branches": branches, "branch_generated": fork_gen, "branch_prefill": fork_pre,
               "branch_inherited_not_evaluated": inherited, "forks_with_state_adopted": state_adopt,
               "state_adoption_rate": round(state_adopt / forks, 3) if forks else "",
               "probe_generated": tot(T, "led_gen_probe"), "kv_evictions": tot(T, "led_kv_evictions"), "mem_waits": tot(T, "led_mem_waits"),
               "busy_tok_s": (tel.get("busy") or {}).get("tok_s"), "busy_temp_c": (tel.get("busy") or {}).get("temp_c"),
               "thermal_limited_share": ((tel.get("by_throttle_reason") or {}).get("sw_thermal") or {}).get("share"), "vram_mib_max": tel.get("vram_process_mib_max")}
        row = {k: ("" if v is None else v) for k, v in row.items()}
        runs.append(row)
        for r in T:
            l = led.get(r["task"], {}); s = ses.get(r["task"], {})
            taskrows.append({"condition": name, "run": job, "task": r["task"], "reward": r.get("reward", ""), "exception": r.get("exception", ""), "status": l.get("status", ""),
                             "wall_s": r.get("led_wall_s", ""), "generated_all": r.get("led_generated", ""), "thinking": r.get("led_thinking", ""),
                             "prefill_all": r.get("led_prefill", ""), "re_prefill_compaction": r.get("led_pf_re_compaction", ""), "re_prefill_fork": r.get("led_pf_re_fork", ""),
                             "thought_forks": sum((b.get("counters") or {}).get("thought_forks") or 0 for b in l.get("branches", [])),
                             "branches": sum(1 for b in l.get("branches", []) if b["role"] == "branch"), "branch_generated": r.get("led_fork_generated", ""),
                             "branch_prefill": r.get("led_fork_prefill", ""), "branch_inherited_not_evaluated": (l.get("thought_fork") or {}).get("fork_inherited_tokens", ""),
                             "forks_with_state_adopted": s.get("branch_state_adopted", ""), "turns": r.get("led_turns", "")})
for path, rows in ((prefix + "_conditions.csv", runs), (prefix + "_tasks.csv", taskrows)):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
tasks = sorted({r["task"] for r in taskrows})
def n(v, d=0): return "" if v == "" else (f"{v:,.{d}f}" if isinstance(v, (int, float)) else str(v))
M = ["| Run | Solved | Timeouts | Ended by itself | Generated, all branches and probes | per solved task | Solved per GPU-hour | Thinking share | Prompt evaluated again | share of prompt | Forks | finished | Branches | State adopted | Busy tok/s | Thermal-limited share |",
     "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for r in runs:
    M.append(f"| {r['condition']} ({r['run']}) | {r['solved']}/{r['tasks']} | {r['timeouts']} | {r['ended_by_itself']} | {n(r['generated_all'])} | {n(r['generated_per_solved'])} | {r['solved_per_gpu_hour']} | "
             f"{r['thinking_share']} | {n(r['re_prefill'])} | {r['re_prefill_share']} | {r['thought_forks']} | {r['forks_finished']} | {r['branches']} | {r['forks_with_state_adopted']} | {r['busy_tok_s']} | {r['thermal_limited_share']} |")
M += ["", "| Task | " + " | ".join(f"{r['condition']}" + (f" ({r['run'][-1]})" if sum(1 for x in runs if x['condition'] == r['condition']) > 1 else "") for r in runs) + " | Solved in |", "|---|" + "---|" * (len(runs) + 1)]
for t in tasks:
    cells = []
    for r in runs:
        x = [y for y in taskrows if y["run"] == r["run"] and y["task"] == t]
        cells.append("" if not x else ("1" if x[0]["reward"] in ("1.0", "1") else "0") + ("" if "Timeout" not in x[0]["exception"] else " t"))
    M.append(f"| {t} | " + " | ".join(cells) + f" | {sum(1 for c in cells if c.startswith('1'))} of {sum(1 for c in cells if c)} |")
M.append("\n`t`: the harness stopped the agent at the task's time limit (the workspace is scored as it was).")
open(prefix + ".md", "w").write("\n".join(M) + "\n")
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 3, figsize=(17, 0.42 * len(runs) + 2.6), gridspec_kw={"width_ratios": [1.5, 1, 1]})
lab = [f"{r['condition']}" + (f" #{r['run'][-1]}" if sum(1 for x in runs if x['condition'] == r['condition']) > 1 else "") for r in runs]; y = range(len(runs))
a = ax[0]; a.set_title("Task outcome (dark: solved, t: stopped at time limit)", loc="left", fontsize=10)
for i, r in enumerate(runs):
    for j, t in enumerate(tasks):
        x = [z for z in taskrows if z["run"] == r["run"] and z["task"] == t]
        if not x: continue
        ok = x[0]["reward"] in ("1.0", "1")
        a.add_patch(plt.Rectangle((j + 0.04, i - 0.42), 0.92, 0.84, color="#2a78d6" if ok else "#e6eaf0"))
        if "Timeout" in x[0]["exception"]: a.text(j + 0.5, i, "t", ha="center", va="center", fontsize=8, color="white" if ok else "#5a6b7d")
a.set_xlim(0, len(tasks)); a.set_ylim(len(runs) - 0.5, -0.5); a.set_yticks(list(y)); a.set_yticklabels([f"{l}  {r['solved']}/{r['tasks']}" for l, r in zip(lab, runs)])
a.set_xticks([j + 0.5 for j in range(len(tasks))]); a.set_xticklabels([t[:14] for t in tasks], rotation=35, ha="right", fontsize=8)
a = ax[1]; a.set_title("Generated tokens, all branches (thousands)", loc="left", fontsize=10)
g = [(r["generated_all"] or 0) / 1e3 for r in runs]; th = [(r["thinking"] or 0) / 1e3 for r in runs]
a.barh(list(y), th, color="#2a78d6", height=0.6, label="thinking"); a.barh(list(y), [x - t for x, t in zip(g, th)], left=th, color="#2e9d6b", height=0.6, label="other")
for i, v in enumerate(g): a.text(v + max(g) * 0.01, i, f"{v:,.0f}", va="center", fontsize=8)
a.set_ylim(len(runs) - 0.5, -0.5); a.set_yticks([]); a.legend(frameon=False, fontsize=8, loc="upper right"); a.set_xlim(0, max(g) * 1.15)
a = ax[2]; a.set_title("Prompt tokens evaluated (thousands)", loc="left", fontsize=10)
p = [(r["prefill_all"] or 0) / 1e3 for r in runs]; rp = [(r["re_prefill"] or 0) / 1e3 for r in runs]
a.barh(list(y), rp, color="#d9772b", height=0.6, label="evaluated again"); a.barh(list(y), [x - t for x, t in zip(p, rp)], left=rp, color="#2e9d6b", height=0.6, label="new")
for i, v in enumerate(p): a.text(v + max(p) * 0.01, i, f"{v:,.0f}", va="center", fontsize=8)
a.set_ylim(len(runs) - 0.5, -0.5); a.set_yticks([]); a.legend(frameon=False, fontsize=8, loc="upper right"); a.set_xlim(0, max(p) * 1.15)
for a in ax:
    for s in ("top", "right", "left"): a.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(prefix + ".png", dpi=110)
print("\n".join(M))
