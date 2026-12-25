#!/usr/bin/env python3
"""Aggregates of the PRELIMINARY five-arm stage (docs/test-time-scaling-protocol.md, addendum 1).

    scripts/tts_pre_report.py [results/tts/gpu] [--out results/tts/pre] [--figures docs/figures]

Reads, per slot directory `tts_P*` written by scripts/gpu_slot/tts/run_pre.sh: slot.json (conditions of the slot and
the arms' own records without any text) and trials.csv (scripts/summarize_harbor_job.py: the reward Harbor recorded
and the server's ledger sums). It never opens a verifier directory, a test log, a solution, a session trace or a
task statement. Writes slots.csv, trials.csv, summary.json, summary.md, the GPU samples of every slot and PNG figures.

Solved: a recorded reward of 1. Attempted: trials WITH a recorded reward. A trial without one is missing: listed,
in neither number, never counted as 0. The two budget definitions (wall, token) are never put in one table.
Everything here is a development measurement on development tasks, not an official score."""
import argparse, csv, glob, json, os, shutil, statistics, sys

ARMS = {"1": "1 single", "2": "2 independent", "3": "3 flat sharing", "4": "4 hierarchical", "5": "5 hier.+verify+retry", "4b": "4b hierarchical, leads low",
        "5b": "5b hier.+verify+critic+retry"}
SCOUT, LEADS, VERIFY = {"3", "4", "5", "4b", "5b"}, {"4", "5", "4b", "5b"}, {"5", "5b"}
NOTE = ("PRELIMINARY: development tasks, at most 12 trials per arm and budget definition. No conclusion from single runs. "
        "A small sample that shows no difference is NOT evidence that the arms are equally capable. Speed is not ability.")
W = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
# Slots that were repeated as a whole (protocol addenda): kept, listed with their numbers, in no table.
SUPERSEDED = {"P1_W_s1101_arm2": "one trial (wdm-design) ran as a fallback because the keep-alive shell under tini was taken for running state (addendum 1b); repeated as P1_W_s1101_arm2r"}


def fnum(v):
    return None if v in (None, "") else float(v)


def load(root):
    sets = json.load(open(os.path.join(W, "benchmarks", "terminal_bench", "tts_sets.json")))
    meta = {t["task"]: t for t in sets["tasks"]}
    slots, trials = [], []
    for d in sorted(glob.glob(os.path.join(root, "tts_P*")) + glob.glob(os.path.join(root, "tts_Q*"))):
        try:
            slot = json.load(open(os.path.join(d, "slot.json")))
        except Exception:
            continue
        try:
            rows = list(csv.DictReader(open(os.path.join(d, "trials.csv"))))
        except Exception:
            rows = []
        own = {a["trial"]: a for a in slot.get("trials") or []}
        slot["dir"] = d
        slot["arm5"] = str(slot["arm5"])
        slot["superseded"] = SUPERSEDED.get(slot["slot"])
        slot["n_rows"] = len(rows)
        slots.append(slot)
        for r in rows:
            a = own.get(r["trial"]) or {}
            tot, bud, sel = a.get("totals") or {}, a.get("budget") or {}, a.get("selection") or {}
            stops = [s.get("what", "") for s in bud.get("stops") or []]
            reward = fnum(r.get("reward"))
            fin = a.get("final_status")
            ended = "missing record" if not a else ("by itself" if fin == "done" else "token budget" if any(s.startswith("token_budget") for s in stops) and bud.get("tokens_used", 0) >= 0.9 * (bud.get("token_budget") or 1e18)
                                                    else "wall clock" if any(s.startswith("wall") for s in stops) or fin == "timeout" else str(fin))
            by = a.get("by_role") or {}
            t = {"slot": slot["slot"], "budget": slot["budget"], "seed": slot["seed"], "arm": slot["arm5"], "task": r["task"], "stratum": meta.get(r["task"], {}).get("stratum"),
                 "expert_hours": meta.get(r["task"], {}).get("expert_hours"), "reward": reward, "solved": None if reward is None else int(reward >= 1), "exception": r.get("exception") or "",
                 "ended": ended, "wall_used_s": bud.get("wall_used_s"), "generated": fnum(r.get("led_generated")) if fnum(r.get("led_generated")) is not None else tot.get("generated_tokens"),
                 "prompt_rows": fnum(r.get("led_prefill")) if fnum(r.get("led_prefill")) is not None else tot.get("prompt_rows"), "cached_tokens": tot.get("cached_tokens"),
                 "gpu_row_share_s": fnum(r.get("led_gpu_row_share_s")) if fnum(r.get("led_gpu_row_share_s")) is not None else tot.get("gpu_row_share_s"),
                 "sessions": tot.get("sessions"), "attempts": tot.get("attempts"), "verification_rounds": tot.get("verification_rounds"), "retries": tot.get("retries"),
                 "fallback": a.get("fallback") or "", "final_session": a.get("final_session"), "root": (a.get("tree") or {}).get("root"),
                 "plans": sum(1 for g in (a.get("tree") or {}).get("groups") or [] if g.get("plan")) if a.get("tree") else None,
                 "candidates": sum(1 for c in sel.get("candidates") or [] if c.get("n_changes")), "attempts_done": sum(1 for c in sel.get("candidates") or [] if c.get("status") == "done"),
                 "chosen": sel.get("chosen"), "chosen_verdict": sel.get("chosen_verdict"), "verdicts": "/".join(str(c.get("verdict")) for c in sel.get("candidates") or [] if c.get("verdict")),
                 "retry_merged": any(x.get("merged") for x in sel.get("retries") or []), "rebuttal": (sel.get("rebuttal") or {}).get("result"),
                 "rebuttal_overruled": (sel.get("rebuttal") or {}).get("overruled_verifier"), "sandbox_ops_failed": (a.get("sandbox_ops") or {}).get("failed"),
                 "sandbox_s": (a.get("sandbox_ops") or {}).get("seconds")}
            for role in ("scout", "lead", "attempt", "verifier", "judge", "critic", "retry", "finalize", "solver"):
                t["gen_" + role] = (by.get(role) or {}).get("generated_tokens")
            t["superseded"] = bool(slot["superseded"])
            trials.append(t)
    return slots, trials


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def agg(slots, trials, budget, seed=None):
    """One table: per arm for one budget definition (and one seed, or all)."""
    out = {}
    base = {}
    for t in trials:
        if t["budget"] == budget and t["arm"] == "1" and t["solved"] is not None:
            base.setdefault(t["task"], []).append(t["solved"])
    for arm in ARMS:
        ts = [t for t in trials if t["budget"] == budget and t["arm"] == arm and (seed is None or t["seed"] == seed)]
        ss = [s for s in slots if s["budget"] == budget and s["arm5"] == arm and (seed is None or s["seed"] == seed)]
        if not ss:
            continue
        att = [t for t in ts if t["solved"] is not None]
        solved = sum(t["solved"] for t in att)
        dev_h, script_h = sum(s["slot_wall_s"] for s in ss) / 3600, sum(s["script_s"] for s in ss) / 3600
        gk = [t["gpu_row_share_s"] for t in ts]
        attr_h = sum(gk) / 3600 if ts and all(g is not None for g in gk) else None
        gen = [t["generated"] for t in ts if t["generated"] is not None]
        mine = {}
        for t in att:
            mine.setdefault(t["task"], []).append(t["solved"])
        a = {"slots": len(ss), "seeds": sorted({s["seed"] for s in ss}), "trials": len(ts), "attempted": len(att), "solved": solved, "missing": len(ts) - len(att),
             "missing_trials": [f"{t['task']} (seed {t['seed']}: {t['exception'] or 'no reward recorded'})" for t in ts if t["solved"] is None],
             "by_stratum": {s: [sum(t["solved"] for t in att if t["stratum"] == s), sum(1 for t in att if t["stratum"] == s)] for s in ("short", "medium", "long")},
             "wall_used_s_mean": mean([t["wall_used_s"] for t in ts]), "generated_total": sum(gen) if gen else None, "generated_trials_counted": len(gen),
             "generated_per_trial": mean(gen), "prompt_rows_per_trial": mean([t["prompt_rows"] for t in ts]), "cached_tokens_per_trial": mean([t["cached_tokens"] for t in ts]),
             "by_role_per_trial": {r: mean([t["gen_" + r] or 0 for t in ts if t["sessions"] is not None]) for r in ("scout", "lead", "attempt", "verifier", "judge", "critic", "retry", "finalize")},
             "device_hours": round(dev_h, 3), "script_hours": round(script_h, 3), "attributed_gpu_hours": None if attr_h is None else round(attr_h, 3),
             "solved_per_device_hour": round(solved / dev_h, 3) if dev_h and att else None, "solved_per_script_hour": round(solved / script_h, 3) if script_h and att else None,
             "solved_per_attributed_gpu_hour": round(solved / attr_h, 3) if attr_h and att else None,
             "solved_per_million_generated": round(1e6 * solved / sum(gen), 3) if gen and sum(gen) and att else None,
             "ended": {k: sum(1 for t in ts if t["ended"] == k) for k in sorted({t["ended"] for t in ts})},
             "fallbacks": [f"{t['task']} (seed {t['seed']}): {t['fallback']}" for t in ts if t["fallback"]],
             "solved_tasks": sorted({(t["task"], t["expert_hours"]) for t in att if t["solved"]}, key=lambda x: (x[1] or 0, x[0])),
             "max_expert_hours_solved": max((t["expert_hours"] or 0 for t in att if t["solved"]), default=None),
             "solved_never_by_arm1": sorted(f"{k} ({[t['expert_hours'] for t in att if t['task'] == k][0]:g} h)" for k, v in mine.items() if sum(v) and k in base and not sum(base[k])),
             "solved_by_arm1_never_here": sorted(k for k, v in base.items() if sum(v) and k in mine and not sum(mine[k])),
             "root_reports": {k: sum(1 for t in ts if t["root"] == k) for k in ("report", "commands")} if arm in SCOUT else None,
             "plans_written": [sum(t["plans"] or 0 for t in ts), 2 * sum(1 for t in ts if t["plans"] is not None)] if arm in LEADS else None,
             "trials_with_candidate": sum(1 for t in ts if t["candidates"]) if arm != "1" else None,
             "verdicts": {v: sum(t["verdicts"].split("/").count(v) for t in ts) for v in ("PASS", "FAIL", "unknown", "inconsistent")} if arm in VERIFY else None,
             "solved_by_chosen_verdict": {v: [sum(t["solved"] for t in att if str(t["chosen_verdict"]) == v), sum(1 for t in att if str(t["chosen_verdict"]) == v)]
                                          for v in sorted({str(t["chosen_verdict"]) for t in att})} if arm in VERIFY else None,
             "retries": sum(t["retries"] or 0 for t in ts) if arm in VERIFY else None, "retries_merged": sum(1 for t in ts if t["retry_merged"]) if arm in VERIFY else None,
             "rebuttals": ({k: sum(1 for t in ts if t["rebuttal"] == k) for k in ("HOLDS", "DEFECTS", "unknown")} | {"overruled_verifier": sum(1 for t in ts if t["rebuttal_overruled"])}) if arm == "5b" else None,
             "sandbox_ops_failed": sum(t["sandbox_ops_failed"] or 0 for t in ts), "sandbox_s_per_trial": mean([t["sandbox_s"] for t in ts])}
        out[arm] = a
    return out


def table(a, budget):
    f = lambda v, n=0: "n/a" if v is None else f"{v:,.{n}f}"
    h = ["Arm", "Seeds", "Solved / attempted", "Missing", "short", "medium", "long", "Trial wall s (mean)", "Generated tokens / trial", "Prompt rows / trial", "Device h", "Solved / device h",
         "Solved / script h", "Solved / attributed GPU h"] + (["Solved / M generated tokens", "Ended: itself / tokens / wall"] if budget == "token" else [])
    lines = ["| " + " | ".join(h) + " |", "|" + "---|" * len(h)]
    for arm, x in a.items():
        st = x["by_stratum"]
        row = [ARMS[arm], ", ".join(map(str, x["seeds"])), f"{x['solved']} / {x['attempted']}", str(x["missing"])] + [f"{st[s][0]} / {st[s][1]}" for s in ("short", "medium", "long")] + \
              [f(x["wall_used_s_mean"]), f(x["generated_per_trial"]), f(x["prompt_rows_per_trial"]), f(x["device_hours"], 2), f(x["solved_per_device_hour"], 2), f(x["solved_per_script_hour"], 2),
               f(x["solved_per_attributed_gpu_hour"], 2)]
        if budget == "token":
            e = x["ended"]
            row += [f(x["solved_per_million_generated"], 1), f"{e.get('by itself', 0)} / {e.get('token budget', 0)} / {e.get('wall clock', 0)}"]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def figures(summary, slots, fig_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False})
    names = {"wall": "Equal wall-clock budget (1,500 s per task)", "token": "Equal token budget (T generated tokens per task)"}
    have = [b for b in ("wall", "token") if summary["all_seeds"].get(b)]
    if not have:
        return []
    made = []
    # 1. solved / attempted per arm: one panel per budget definition (never merged)
    fig, axs = plt.subplots(1, len(have), figsize=(6.2 * len(have), 3.6), squeeze=False)
    for ax, b in zip(axs[0], have):
        a = summary["all_seeds"][b]
        arms = list(a)
        y = range(len(arms))
        ax.barh(y, [a[k]["attempted"] for k in arms], height=0.55, color="#efefef", label="attempted (reward recorded)")
        ax.barh(y, [a[k]["solved"] for k in arms], height=0.55, color="#257de0", label="solved")
        for i, k in enumerate(arms):
            ax.text(a[k]["attempted"] + 0.15, i, f"{a[k]['solved']} / {a[k]['attempted']}" + (f"  ({a[k]['missing']} missing)" if a[k]["missing"] else ""), va="center", color=INK)
        ax.set_yticks(list(y), [ARMS[k] for k in arms]); ax.invert_yaxis(); ax.set_xlim(0, max(a[k]["trials"] for k in arms) + 4); ax.set_xlabel("trials (6 development tasks x seeds)")
        ax.set_title(names[b], loc="left", fontsize=10); ax.tick_params(length=0)
    fig.suptitle("Preliminary, development tasks: solved / attempted per arm (not an official score; too few trials to rank arms)", x=0.01, ha="left", fontsize=10)
    fig.legend(*axs[0][0].get_legend_handles_labels(), frameon=False, loc="lower center", ncol=2, fontsize=8)
    fig.tight_layout(rect=(0, 0.06, 1, 1)); p = os.path.join(fig_dir, "tts_pre_solved.png"); fig.savefig(p, dpi=150); plt.close(fig); made.append(p)
    # 2. generated tokens per trial by role
    roles = [("attempt", "attempts / workers", "#257de0"), ("scout", "scout", "#f47230"), ("lead", "leads", "#00b894"), ("verifier", "verifiers + judge + critic", "#f2a600"), ("retry", "retry + finalising", "#ee7fac")]
    fig, axs = plt.subplots(1, len(have), figsize=(6.2 * len(have), 3.6), squeeze=False)
    for ax, b in zip(axs[0], have):
        a = summary["all_seeds"][b]
        arms = list(a)
        left = [0.0] * len(arms)
        for r, lab, col in roles:
            v = [(a[k]["by_role_per_trial"].get(r) or 0) + ((a[k]["by_role_per_trial"].get("judge") or 0) + (a[k]["by_role_per_trial"].get("critic") or 0) if r == "verifier" else 0) + ((a[k]["by_role_per_trial"].get("finalize") or 0) if r == "retry" else 0) for k in arms]
            ax.barh(range(len(arms)), v, left=left, height=0.55, color=col, edgecolor="white", linewidth=1.5, label=lab)
            left = [x + y for x, y in zip(left, v)]
        for i, k in enumerate(arms):
            ax.text(left[i] + max(left) * 0.01, i, f"{left[i]:,.0f}", va="center", color=INK)
        ax.set_yticks(range(len(arms)), [ARMS[k] for k in arms]); ax.invert_yaxis(); ax.set_xlim(0, max(left) * 1.18 if max(left) else 1); ax.set_xlabel("generated tokens per trial (mean, all sessions)")
        ax.set_title(names[b], loc="left", fontsize=10); ax.tick_params(length=0); ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    fig.suptitle("Preliminary: what each arm generated per task, by role of the session", x=0.01, ha="left", fontsize=10)
    fig.legend(*axs[0][0].get_legend_handles_labels(), frameon=False, loc="lower center", ncol=5, fontsize=8)
    fig.tight_layout(rect=(0, 0.06, 1, 1)); p = os.path.join(fig_dir, "tts_pre_tokens.png"); fig.savefig(p, dpi=150); plt.close(fig); made.append(p)
    # 3. conditions of the slots: temperature and clock, cold start and steady state
    ss = sorted(slots, key=lambda s: s["slot"])
    if ss:
        fig, axs = plt.subplots(1, 2, figsize=(12.4, 0.32 * len(ss) + 1.6), sharey=True)
        y = range(len(ss))
        g = lambda s, k: (s.get("gpu") or {}).get(k)
        for ax, (k0, k1, lab) in zip(axs, (("temperature_c_start", "temperature_c_mean_steady", "GPU temperature, C"), ("clock_mhz_max", "clock_mhz_mean_steady", "GPU clock, MHz"))):
            for i, s in enumerate(ss):
                if g(s, k0) is not None and g(s, k1) is not None:
                    ax.plot([g(s, k0), g(s, k1)], [i, i], color=GRID, linewidth=2, zorder=1)
            ax.scatter([g(s, k0) for s in ss], list(y), s=42, color="#9dc8f7", label="cold (start)" if k0.startswith("temp") else "maximum", zorder=2)
            ax.scatter([g(s, k1) for s in ss], list(y), s=42, color="#1757ac", label="steady state (second half of the load)", zorder=2)
            ax.set_xlabel(lab); ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True); ax.tick_params(length=0); ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -1.6 / max(4, len(ss))), ncol=2)
        axs[0].set_yticks(list(y), [s["slot"] for s in ss]); axs[0].invert_yaxis()
        fig.suptitle("Preliminary: conditions of each slot (the GPU throttles near 85 C)", x=0.01, ha="left", fontsize=10)
        fig.tight_layout(); p = os.path.join(fig_dir, "tts_pre_conditions.png"); fig.savefig(p, dpi=150); plt.close(fig); made.append(p)
    return made


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?", default=os.path.join(W, "results", "tts", "gpu"))
    ap.add_argument("--out", default=os.path.join(W, "results", "tts", "pre"))
    ap.add_argument("--figures", default=os.path.join(W, "docs", "figures"))
    a = ap.parse_args()
    all_slots, all_trials = load(a.root)
    slots, trials = [s for s in all_slots if not s["superseded"]], [t for t in all_trials if not t["superseded"]]
    os.makedirs(os.path.join(a.out, "gpu"), exist_ok=True)
    scols = ["slot", "budget", "seed", "arm", "token_budget", "trials", "attempted", "solved", "missing", "run_exit", "slot_wall_s", "script_s", "cooldown_s", "generated_total", "prompt_rows_total",
             "gpu_row_share_s_total", "temperature_c_before_cooldown", "temperature_c_start", "temperature_c_max", "temperature_c_mean_steady", "clock_mhz_min", "clock_mhz_max", "clock_mhz_mean_load",
             "clock_mhz_mean_steady", "power_w_mean_load", "utilization_mean", "vram_peak_mib", "samples", "samples_at_or_above_83c", "host_idle_min", "host_load_max", "source", "superseded"]
    with open(os.path.join(a.out, "slots.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=scols); w.writeheader()
        for s in all_slots:
            ts = [t for t in all_trials if t["slot"] == s["slot"]]
            tot = lambda k: (round(sum(t[k] for t in ts), 1) if ts and all(t[k] is not None for t in ts) else "")
            idle, loadmax = [], []
            try:
                for ln in open(os.path.join(os.path.dirname(s["dir"]), os.path.basename(s["dir"]) + "_hostload.txt")):
                    p = ln.split()
                    idle.append(float(p[p.index("idle") + 1])); loadmax.append(float(p[p.index("load") + 1]))
            except Exception:
                pass
            s["host_idle_min"], s["host_load_max"] = (min(idle) if idle else None), (max(loadmax) if loadmax else None)
            g = s.get("gpu") or {}
            row = {"slot": s["slot"], "budget": s["budget"], "seed": s["seed"], "arm": s["arm5"], "token_budget": s["token_budget"], "trials": len(ts), "attempted": sum(t["solved"] is not None for t in ts),
                   "solved": sum(t["solved"] or 0 for t in ts), "missing": sum(t["solved"] is None for t in ts), "run_exit": s["run_exit"], "slot_wall_s": s["slot_wall_s"], "script_s": s["script_s"],
                   "cooldown_s": s["cooldown_s"], "generated_total": tot("generated"), "prompt_rows_total": tot("prompt_rows"), "gpu_row_share_s_total": tot("gpu_row_share_s"),
                   "host_idle_min": s["host_idle_min"], "host_load_max": s["host_load_max"], "source": s.get("source"), "superseded": s["superseded"] or ""}
            row.update({k: g.get(k) for k in scols if k in g})
            w.writerow(row)
            for ext in ("_gpu.csv", "_hostload.txt"):
                src = os.path.join(os.path.dirname(s["dir"]), os.path.basename(s["dir"]) + ext)
                if os.path.exists(src):
                    shutil.copy(src, os.path.join(a.out, "gpu", s["slot"] + ext))
    if all_trials:
        with open(os.path.join(a.out, "trials.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(all_trials[0])); w.writeheader(); w.writerows(all_trials)
    summary = {"note": NOTE, "slots": len(slots), "trials": len(trials), "script_hours_total": round(sum(s["script_s"] for s in all_slots) / 3600, 3),
               "device_hours_total": round(sum(s["slot_wall_s"] for s in all_slots) / 3600, 3),
               "superseded": [{"slot": s["slot"], "why": s["superseded"], "solved": sum(t["solved"] or 0 for t in all_trials if t["slot"] == s["slot"]),
                               "attempted": sum(t["solved"] is not None for t in all_trials if t["slot"] == s["slot"]), "script_s": s["script_s"]} for s in all_slots if s["superseded"]], "token_budget": sorted({s["token_budget"] for s in slots if s["budget"] == "token"}),
               "all_seeds": {b: agg(slots, trials, b) for b in ("wall", "token")},
               "by_seed": {b: {str(sd): agg(slots, trials, b, sd) for sd in sorted({s["seed"] for s in slots if s["budget"] == b})} for b in ("wall", "token")}}
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1, default=str)
    md = [f"# Preliminary five-arm stage: aggregates\n\n{NOTE}\n\nSlots {summary['slots']}, trials {summary['trials']}, script time {summary['script_hours_total']} h (cool-down included), device time {summary['device_hours_total']} h (both with superseded slots; the plumbing check is not in them).\n"
          + "".join(f"\nSuperseded slot (in no table): {x['slot']}: {x['solved']} / {x['attempted']} solved; {x['why']}.\n" for x in summary["superseded"])]
    for b, title in (("wall", "Equal wall-clock budget (W)"), ("token", f"Equal token budget (T = {summary['token_budget']})")):
        if not summary["all_seeds"][b]:
            md.append(f"## {title}\n\nNot run.\n"); continue
        md.append(f"## {title}: all seeds\n\n{table(summary['all_seeds'][b], b)}\n")
        for sd, x in summary["by_seed"][b].items():
            md.append(f"### {title}, seed {sd}\n\n{table(x, b)}\n")
        for arm, x in summary["all_seeds"][b].items():
            md.append(f"* {ARMS[arm]}: solved tasks {[f'{t} ({h:g} h)' for t, h in x['solved_tasks']] or 'none'}; solved and never by arm 1: {x['solved_never_by_arm1'] or 'none'}; solved by arm 1 and never here: "
                      f"{x['solved_by_arm1_never_here'] or 'none'}; missing: {x['missing_trials'] or 'none'}; fallbacks: {x['fallbacks'] or 'none'}; ended: {x['ended']}"
                      + (f"; scout: {x['root_reports']}" if x["root_reports"] is not None else "") + (f"; plans written {x['plans_written'][0]} of {x['plans_written'][1]}" if x["plans_written"] else "")
                      + (f"; trials with a candidate {x['trials_with_candidate']} of {x['trials']}" if x["trials_with_candidate"] is not None else "")
                      + (f"; verdicts {x['verdicts']}; solved by verdict of the merged candidate {x['solved_by_chosen_verdict']}; retries {x['retries']} (merged {x['retries_merged']})" if x["verdicts"] is not None else "") + (f"; critic {x['rebuttals']}" if x.get("rebuttals") else "")
                      + f"; sandbox operations failed {x['sandbox_ops_failed']}")
        md.append("")
    open(os.path.join(a.out, "summary.md"), "w").write("\n".join(md))
    print("\n".join(md))
    try:
        os.makedirs(a.figures, exist_ok=True)
        print("figures:", figures(json.loads(json.dumps(summary, default=str)), all_slots, a.figures))
    except Exception as e:
        print("figures not written:", e)


if __name__ == "__main__":
    sys.exit(main())
