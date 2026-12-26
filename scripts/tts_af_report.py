#!/usr/bin/env python3
"""Aggregates of the redesigned PRELIMINARY comparison on the calibration set (docs/test-time-scaling-protocol.md,
addenda 3 and 3a): arm A single agent, B fixed hierarchical, C Adaptive Fork, D Adaptive Fork + independent check.

    scripts/tts_af_report.py [results/tts/gpu] [--out results/tts/af] [--figures docs/figures]

Reads slot.json (the slot's conditions and the arms' own records, no text) and trials.csv (the reward Harbor
recorded, the server's ledger sums) of the slots `tts_C*` (calibration: arm A) and `tts_E*`. It never opens a
verifier directory, a test log, a session trace or a task statement. The three budget conditions (wall, token,
gpu) are never put in one table. A trial without a recorded reward is MISSING: listed, never counted as 0.
Rows marked ARITHMETIC are the measured arm A run cut at the budget, not a run of their own."""
import argparse, csv, glob, json, os, sys, tomllib

ARMS = {"1": "A single agent", "4b": "B fixed hierarchical (4b)", "C": "C Adaptive Fork", "D": "D Adaptive Fork + independent check", "C2": "C2 Adaptive Fork, revised (addendum 3c)"}
NOTE = ("PRELIMINARY: development tasks (six pilot tasks), 6 trials per slot. Single runs are not conclusions; a small sample that shows no "
        "difference is NOT evidence that the arms are equally capable; speed is not ability.")
W = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
TB2 = os.path.expanduser(os.environ.get("TB2", "~/git/housho-ext/tb2/terminal-bench"))


def fnum(v):
    return None if v in (None, "") else float(v)


def difficulty(task):
    try:
        return tomllib.load(open(os.path.join(TB2, task, "task.toml"), "rb")).get("metadata", {}).get("difficulty")   # declared metadata only
    except Exception:
        return None


def load(root):
    slots, trials = [], []
    for d in sorted(glob.glob(os.path.join(root, "tts_C*")) + glob.glob(os.path.join(root, "tts_E*")) + glob.glob(os.path.join(root, "tts_F*"))):
        try:
            slot = json.load(open(os.path.join(d, "slot.json")))
            rows = list(csv.DictReader(open(os.path.join(d, "trials.csv"))))
        except Exception:
            continue
        slot["arm5"] = str(slot["arm5"]); slot["dir"] = d
        slots.append(slot)
        own = {a["trial"]: a for a in slot.get("trials") or []}
        for r in rows:
            a = own.get(r["trial"]) or {}
            tot, bud = a.get("totals") or {}, a.get("budget") or {}
            ss = a.get("sessions") or []
            fk = next((s.get("fork") for s in ss if s.get("fork")), None) or {}
            af, btf, roles = fk.get("af") or {}, fk.get("btf") or {}, fk.get("roles") or {}
            led = fk.get("ledger") or {}
            # A session stopped from outside (wall clock, GPU budget) is read while it still runs: its result holds no
            # counters yet (they would read as zeros). They are MISSING for such a trial; the server's ledger, written
            # when the session is closed, still says how many branches were made and what they generated.
            if any(s.get("stopped_by") in ("wall", "gpu_budget") for s in ss):
                af, btf = {}, {}
            nb = int(led.get("branches") or 0)
            br = fk.get("branches") or []
            reward = fnum(r.get("reward"))
            bgen = (roles.get("branch") or {}).get("generated_tokens")
            bgpu = (roles.get("branch") or {}).get("gpu_row_share_s")
            wasted = fk.get("wasted_generated")
            t = {"slot": slot["slot"], "budget": slot["budget"], "seed": slot["seed"], "arm": slot["arm5"], "task": r["task"], "difficulty": difficulty(r["task"]),
                 "reward": reward, "solved": None if reward is None else int(reward >= 1), "exception": r.get("exception") or "",
                 "final_status": a.get("final_status"), "fallback": a.get("fallback") or "", "wall_used_s": bud.get("wall_used_s"),
                 "generated": tot.get("generated_tokens") if tot.get("generated_tokens") is not None else fnum(r.get("led_generated")),
                 "prompt_rows": tot.get("prompt_rows") if tot.get("prompt_rows") is not None else fnum(r.get("led_prefill")),
                 "gpu_row_share_s": tot.get("gpu_row_share_s") if tot.get("gpu_row_share_s") is not None else fnum(r.get("led_gpu_row_share_s")),
                 "sessions": tot.get("sessions"),
                 "forks": btf.get("btf_forks") if btf else ((nb + 2) // 3 if fk else None),
                 "forks_unrecorded": (nb + 2) // 3 if fk and not btf else 0, "unrecorded_generated": led.get("generated_tokens") if fk and not btf and nb else 0,
                 "unrecorded_gpu_s": led.get("gpu_row_share_s") if fk and not btf and nb else 0, "forks_why": af.get("forks_why") if af else None,
                 "due_not_forked": af.get("due_not_forked"), "trig_same_failure": af.get("same_failure"), "trig_unknown_cause": af.get("unknown_cause"),
                 "trig_requested": (af.get("requested") or 0) + (af.get("decompose") or 0) if af else None, "verify_requested": af.get("verify_requested"), "fail_seen": af.get("fail_seen"), "max_same": af.get("max_same"),
                 "branches": btf.get("btf_branches") if btf else (led.get("branches") if led else None),
                 "adopted": (btf.get("btf_adopt_solved") or 0) + (btf.get("btf_adopt_partial") or 0) if btf else None, "findings_only": btf.get("btf_findings_only"),
                 "fork_generated": btf.get("btf_generated") if btf else led.get("generated_tokens"), "fork_cap": btf.get("btf_cap"),
                 "branch_generated": bgen, "branch_gpu_s": bgpu, "wasted_generated": wasted if br else (0 if fk and not (led.get("branches") or 0) else None),
                 # attributed GPU seconds of the branches that were not adopted (measured per branch in the server's ledger)
                 "wasted_gpu_s": fk.get("wasted_gpu_s") if fk.get("wasted_gpu_s") is not None else (0 if fk and not (led.get("branches") or 0) else None),
                 "skipped_no_budget": btf.get("btf_skipped_no_budget"), "skipped_live_state": btf.get("btf_skipped_live_state"), "skipped_no_isolation": btf.get("btf_skipped_no_isolation"),
                 "skipped_no_plan": btf.get("btf_skipped_no_plan"), "skipped_no_room": btf.get("btf_skipped_no_room"),
                 "checks": af.get("checks"), "check_pass": af.get("check_pass"), "check_fail": af.get("check_fail"), "check_unknown": af.get("check_unknown"),
                 "check_skipped": af.get("check_skipped"), "check_generated": af.get("check_generated"), "check_s": af.get("check_s"),
                 "fork_record": bool(fk), "result_record": bool(af), "sandbox_ops_failed": (a.get("sandbox_ops") or {}).get("failed"),
                 "plans": sum(1 for g in (a.get("tree") or {}).get("groups") or [] if g.get("plan")) if a.get("tree") else None}
            trials.append(t)
    return slots, trials


def sm(ts, k):
    xs = [t[k] for t in ts if t.get(k) is not None]
    return sum(xs) if xs else None


def agg(slots, trials, budget, seed):
    out = {}
    for arm in ARMS:
        ss = [s for s in slots if s["budget"] == budget and s["arm5"] == arm and s["seed"] == seed]
        ts = [t for t in trials if t["budget"] == budget and t["arm"] == arm and t["seed"] == seed]
        if not ss:
            continue
        att = [t for t in ts if t["solved"] is not None]
        solved = sum(t["solved"] for t in att)
        dev_h = sum(s["slot_wall_s"] for s in ss) / 3600
        g = sm(ts, "gpu_row_share_s")
        sol = [t for t in att if t["solved"]]
        why = {}
        for t in ts:
            for w in (t["forks_why"] or "").split(","):
                if w: why[w] = why.get(w, 0) + 1
        out[arm] = {"slots": [s["slot"] for s in ss], "kind": "measured", "trials": len(ts), "attempted": len(att), "solved": solved, "missing": len(ts) - len(att),
                    "missing_trials": [t["task"] + (": " + t["exception"] if t["exception"] else "") for t in ts if t["solved"] is None],
                    "solved_tasks": sorted(t["task"] for t in sol), "by_difficulty": {d: [sum(t["solved"] for t in att if t["difficulty"] == d), sum(1 for t in att if t["difficulty"] == d)] for d in ("medium", "hard")},
                    "device_hours": round(dev_h, 3), "solved_per_device_hour": round(solved / dev_h, 2) if dev_h and att else None,
                    "attributed_gpu_hours": None if g is None else round(g / 3600, 3), "solved_per_attributed_gpu_hour": round(solved / (g / 3600), 2) if g and att else None,
                    "wall_used_s_mean": round(sm(ts, "wall_used_s") / len(ts), 0) if sm(ts, "wall_used_s") is not None else None,
                    "generated_total": sm(ts, "generated"), "generated_per_solved_trial": round(sm(sol, "generated") / len(sol)) if sol and sm(sol, "generated") is not None else None,
                    "generated_total_per_solved": round(sm(ts, "generated") / solved) if solved and sm(ts, "generated") is not None else None,
                    "prompt_rows_total": sm(ts, "prompt_rows"), "fallbacks": [t["task"] + ": " + t["fallback"] for t in ts if t["fallback"]],
                    "ended": {k: sum(1 for t in ts if t["final_status"] == k) for k in sorted({str(t["final_status"]) for t in ts})},
                    "sandbox_ops_failed": sm(ts, "sandbox_ops_failed")}
        if arm in ("C", "D", "C2"):
            out[arm].update({"failing_commands_seen": sm(ts, "fail_seen"), "max_identical_failures": max([t["max_same"] for t in ts if t["max_same"] is not None], default=None)})
            out[arm].update({"fork_records": sum(t["fork_record"] for t in ts), "result_records": sum(t["result_record"] for t in ts),
                             "forks": sm(ts, "forks"), "trials_with_fork": sum(1 for t in ts if t["forks"]), "forks_why": why, "due_not_forked": sm(ts, "due_not_forked"),
                             "triggers": {"same_failure": sm(ts, "trig_same_failure"), "unknown_cause": sm(ts, "trig_unknown_cause"), "requested_by_agent": sm(ts, "trig_requested"),
                                          "verify_requested_by_agent": sm(ts, "verify_requested")},
                             "branches": sm(ts, "branches"), "adopted": sm(ts, "adopted"), "findings_only": sm(ts, "findings_only"), "fork_generated": sm(ts, "fork_generated"),
                             "wasted_generated": sm(ts, "wasted_generated"), "wasted_gpu_s": sm(ts, "wasted_gpu_s"),
                             "forks_outcome_not_recorded": sm(ts, "forks_unrecorded"), "outcome_not_recorded_generated": sm(ts, "unrecorded_generated"), "outcome_not_recorded_gpu_s": round(sm(ts, "unrecorded_gpu_s") or 0, 1),
                             "skipped": {k: sm(ts, "skipped_" + k) for k in ("no_budget", "live_state", "no_isolation", "no_plan", "no_room")},
                             "checks": {k: sm(ts, k) for k in ("checks", "check_pass", "check_fail", "check_unknown", "check_skipped", "check_generated", "check_s")},
                             "solved_with_fork": sum(1 for t in sol if t["forks"]), "solved_without_fork": sum(1 for t in sol if not t["forks"])})
        if arm == "4b":
            out[arm]["plans_written"] = [sm(ts, "plans"), 2 * sum(1 for t in ts if t["plans"] is not None)]
    return out


def arithmetic_a(cal, budget):
    """Arm A at a budget below its run: the calibration run cut there (exact for wall clock; token and GPU cuts assume the
    same trajectory under the bound)."""
    if not cal or not cal.get("w_star"):
        return None
    rows, w = cal["rows"], cal["w_star"]
    lim = {"token": ("generated", cal.get("t_star")), "gpu": ("gpu_s", cal.get("g_star"))}.get(budget)
    if not lim or lim[1] is None:
        return None
    k, v = lim
    ok = [r for r in rows if r["reward"] == 1.0 and r["wall_s"] <= w and (r[k] or 0) <= v]
    att = [r for r in rows if r["reward"] is not None]
    return {"kind": "ARITHMETIC (measured arm A run cut at the budget)", "trials": len(rows), "attempted": len(att), "solved": len(ok), "missing": len(rows) - len(att),
            "solved_tasks": sorted(r["task"] for r in ok), "bound": v}


def cell(v, f="{:,.0f}"):
    return "n/a" if v is None else f.format(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?", default=os.path.join(W, "results", "tts", "gpu"))
    ap.add_argument("--out", default=os.path.join(W, "results", "tts", "af"))
    ap.add_argument("--figures", default=os.path.join(W, "docs", "figures"))
    a = ap.parse_args()
    slots, trials = load(a.root)
    if not slots:
        sys.exit("no slot of the redesigned comparison found")
    os.makedirs(a.out, exist_ok=True)
    cal = None
    try:
        cal = json.load(open(os.path.join(W, "results", "tts", "pre", "calibration.json")))
    except Exception:
        pass
    keys = list(trials[0].keys())
    with open(os.path.join(a.out, "trials.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(trials)
    with open(os.path.join(a.out, "slots.csv"), "w", newline="") as f:
        cols = ["slot", "arm5", "budget", "seed", "token_budget", "wall_budget_s", "tasks_at_once", "slot_wall_s", "script_s", "cooldown_s", "run_exit", "source"]
        g = ["temperature_c_before_cooldown", "temperature_c_start", "temperature_c_max", "temperature_c_mean_steady", "clock_mhz_min", "clock_mhz_mean_load", "clock_mhz_mean_steady",
             "power_w_mean_load", "vram_peak_mib", "samples_at_or_above_83c", "samples_under_load"]
        w = csv.writer(f); w.writerow(cols + g)
        for s in slots:
            w.writerow([s.get(c) for c in cols] + [(s.get("gpu") or {}).get(c) for c in g])
    summary = {"note": NOTE, "slots": len(slots), "trials": len(trials), "script_hours_total": round(sum(s["script_s"] for s in slots) / 3600, 3),
               "calibration": {k: v for k, v in (cal or {}).items() if k != "rows"}, "tables": {}}
    md = [f"# Redesigned preliminary comparison (arms A-D on six pilot tasks): aggregates\n\n{NOTE}\n\nSlots {len(slots)}, trials {len(trials)}, script time {summary['script_hours_total']} h (cool-down included).\n"]
    if cal:
        grid = ", ".join(f"{w} s: {n} of {cal['trials']}" for w, n in cal["grid_solved"].items())
        md.append(f"Calibration (arm A, seed 1101, measured): solved within {grid}; "
                  f"W* = {cal.get('w_star')} s ({cal.get('rule')}), T* = {cal.get('t_star')} generated tokens, G* = {cal.get('g_star')} attributed GPU seconds.\n")
    names = {"wall": "Equal wall-clock budget (W*)", "token": "Equal generated-token budget (T*)", "gpu": "Equal attributed-GPU-seconds budget (G*)"}
    for budget in ("wall", "token", "gpu"):
        for seed in sorted({s["seed"] for s in slots if s["budget"] == budget}):
            tab = agg(slots, trials, budget, seed)
            ar = arithmetic_a(cal, budget) if seed == (cal or {}).get("rows", [{}])[0].get("seed") and "1" not in tab else None
            if not tab and not ar:
                continue
            summary["tables"][f"{budget}_s{seed}"] = dict(tab, **({"1 (arithmetic)": ar} if ar else {}))
            md.append(f"## {names[budget]}, seed {seed}\n")
            md.append("| Arm | Solved / attempted | Missing | medium | hard | Trial wall s (mean) | Generated tokens (all trials) | Generated per solved trial | Prompt rows (all trials) | Device h | Solved / device h | Attributed GPU h | Solved / attributed GPU h |")
            md.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
            if ar:
                md.append(f"| A single agent, {ar['kind']} at {ar['bound']:,} | {ar['solved']} / {ar['attempted']} | {ar['missing']} | | | | | | | | | | |")
            for arm, v in tab.items():
                d = v["by_difficulty"]
                md.append(f"| {ARMS[arm]} | {v['solved']} / {v['attempted']} | {v['missing']} | {d['medium'][0]} / {d['medium'][1]} | {d['hard'][0]} / {d['hard'][1]} | {cell(v['wall_used_s_mean'])} | "
                          f"{cell(v['generated_total'])} | {cell(v['generated_per_solved_trial'])} | {cell(v['prompt_rows_total'])} | {v['device_hours']:.2f} | {cell(v['solved_per_device_hour'], '{:.2f}')} | "
                          f"{cell(v['attributed_gpu_hours'], '{:.3f}')} | {cell(v['solved_per_attributed_gpu_hour'], '{:.1f}')} |")
            md.append("")
            for arm, v in tab.items():
                line = f"* {ARMS[arm]}: solved {', '.join(v['solved_tasks']) or 'none'}; missing: {'; '.join(v['missing_trials']) or 'none'}; ended {v['ended']}; fallbacks: {'; '.join(v['fallbacks']) or 'none'}"
                if arm in ("C", "D", "C2"):
                    line += f"; failing commands the triggers saw {cell(v['failing_commands_seen'])} (longest run of identical ones {cell(v['max_identical_failures'])})"
                    line += (f"; fork records {v['fork_records']} of {v['trials']}; counters of the session's own result (triggers, failing commands, adoption, checks) exist for {v['result_records']} of {v['trials']} trials, MISSING for sessions stopped from outside; forks {cell(v['forks'])} in {v['trials_with_fork']} trials {v['forks_why']}; "
                             f"triggers {v['triggers']}; due but not forked {cell(v['due_not_forked'])} {v['skipped']}; branches {cell(v['branches'])}, adopted {cell(v['adopted'])}, findings only {cell(v['findings_only'])}; "
                             f"generated in forks {cell(v['fork_generated'])}; in branches not adopted {cell(v['wasted_generated'])} tokens, {cell(v['wasted_gpu_s'], '{:.0f}')} GPU s; "
                             f"forks seen only in the ledger (session stopped; outcome not recorded) {cell(v['forks_outcome_not_recorded'])}: {cell(v['outcome_not_recorded_generated'])} tokens, {cell(v['outcome_not_recorded_gpu_s'], '{:.0f}')} GPU s; "
                             f"solved with / without a fork {v['solved_with_fork']} / {v['solved_without_fork']}; independent checks {v['checks']}")
                if arm == "4b":
                    line += f"; plans written {v['plans_written'][0]} of {v['plans_written'][1]}"
                md.append(line)
            md.append("")
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    open(os.path.join(a.out, "summary.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        os.makedirs(a.figures, exist_ok=True)
        bars = []
        for key, tab in summary["tables"].items():
            for arm, v in tab.items():
                bars.append((f"{ARMS.get(arm, 'A (arithmetic cut)').split(' ')[0]}\n{key.replace('_s', ' s')}" + ("\n(arithmetic)" if arm not in ARMS else ""), v["solved"], v["attempted"], arm in ARMS))
        if bars:
            fig, ax = plt.subplots(figsize=(max(6, 1.25 * len(bars)), 4.2))
            ax.bar(range(len(bars)), [b[2] for b in bars], color="#d9d9d9", label="attempted (reward recorded)")
            ax.bar(range(len(bars)), [b[1] for b in bars], color=["#2f6f9f" if b[3] else "#9fbfd6" for b in bars], label="solved (light: arithmetic cut of arm A's run)")
            for i, b in enumerate(bars): ax.text(i, b[1] + 0.08, f"{b[1]} / {b[2]}", ha="center", fontsize=9)
            ax.set_xticks(range(len(bars))); ax.set_xticklabels([b[0] for b in bars], fontsize=8); ax.set_ylabel("trials"); ax.set_ylim(0, 7.2)
            ax.set_title("Preliminary, six pilot development tasks: solved per arm, budget condition and seed\n(single runs; not a ranking)", fontsize=10)
            ax.legend(fontsize=8, loc="upper right"); fig.tight_layout(); fig.savefig(os.path.join(a.figures, "tts_af_solved.png"), dpi=130); plt.close(fig)
    except Exception as e:
        print("figure not written:", e)


if __name__ == "__main__":
    main()
