#!/usr/bin/env python3
"""Tables of the test-time scaling evaluation (docs/test-time-scaling-protocol.md, section 7) from finished slots.

    scripts/tts_report.py results/tts/gpu [--set evaluation|development] [--json out.json]
    scripts/tts_report.py --selftest          synthetic slots in a temporary directory (checks the arithmetic only)

Reads, per slot directory `tts_<slot>`: slot.json (written by scripts/gpu_slot/tts/run_slot.sh), trials.csv (written by
scripts/summarize_harbor_job.py: the reward Harbor recorded for the trial and the server's ledger sums) and, when
present, the trials' housho_tts.json (the arm's own record). It never opens a verifier directory, a test log or a
solution. Everything printed is a DEVELOPMENT MEASUREMENT, not an official score.

A trial without a recorded reward (an error of the harness, a slot that was cut) counts as NOT solved and is listed.
Development slots (ids starting with d) and evaluation slots are never put in one table."""
import argparse, csv, glob, itertools, json, os, random, sys, tempfile

ARMS = ["A", "B", "C", "D", "A16", "Bself"]


def load(root, which):
    sets = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "benchmarks", "terminal_bench", "tts_sets.json")))
    meta = {t["task"]: t for t in sets["tasks"]}
    slots, trials = [], []
    for d in sorted(glob.glob(os.path.join(root, "tts_*"))):
        try:
            slot = json.load(open(os.path.join(d, "slot.json")))
            rows = list(csv.DictReader(open(os.path.join(d, "trials.csv"))))
        except Exception:
            continue
        if (slot["slot"][0] == "d") != (which == "development"):
            continue
        slots.append(slot)
        for r in rows:
            t = {"task": r["task"], "arm": slot["arm"], "slot": slot["slot"], "solved": 1 if (r.get("reward") not in (None, "") and float(r["reward"]) >= 1) else 0,
                 "no_reward": r.get("reward") in (None, ""), "gpu_s": float(r["led_gpu_row_share_s"]) if r.get("led_gpu_row_share_s") not in (None, "") else None,
                 "generated": float(r["led_generated"]) if r.get("led_generated") not in (None, "") else None, "prefill": float(r["led_prefill"]) if r.get("led_prefill") not in (None, "") else None,
                 "stratum": meta.get(r["task"], {}).get("stratum"), "expert_hours": meta.get(r["task"], {}).get("expert_hours")}
            try:
                rec = json.load(open(os.path.join(d, "harbor", r["trial"], "agent", "housho_tts.json")))
                t.update(fallback=rec.get("fallback"), attempts=rec["totals"]["attempts"], verification_rounds=rec["totals"]["verification_rounds"], switches=rec["totals"]["switches"],
                         chosen_verdict=(rec.get("selection") or {}).get("chosen_verdict"), wall_used_s=rec["budget"]["wall_used_s"])
                cands = [c for c in (rec.get("selection") or {}).get("candidates") or [] if c.get("n_changes")]
                if rec.get("arm") == "B" and not rec.get("fallback"):
                    t.update(candidates=len(cands), groups=len({c["signature"] for c in cands}), verdicts=[c["verdict"] for c in cands if "verdict" in c])
            except Exception:
                pass
            trials.append(t)
    return slots, trials


def rate_by_task(trials, arm):
    by = {}
    for t in trials:
        if t["arm"] == arm:
            by.setdefault(t["task"], []).append(t["solved"])
    return {k: sum(v) / len(v) for k, v in by.items()}


def boot(values, rng, n=4000):
    """95 % interval of the mean of per-task values, resampling tasks."""
    if not values:
        return (None, None)
    means = sorted(sum(rng.choice(values) for _ in values) / len(values) for _ in range(n))
    return (means[int(0.025 * n)], means[int(0.975 * n) - 1])


def signflip(d, rng, n=20000):
    """Two-sided sign-flip permutation test of mean(d) = 0 over tasks (exact when few tasks differ)."""
    nz = [x for x in d if x != 0]
    if not nz:
        return 1.0
    obs = abs(sum(nz))
    if len(nz) <= 16:
        ge = sum(abs(sum(s * x for s, x in zip(signs, nz))) >= obs - 1e-12 for signs in itertools.product((1, -1), repeat=len(nz)))
        return ge / 2 ** len(nz)
    return (sum(abs(sum(x if rng.random() < 0.5 else -x for x in nz)) >= obs - 1e-12 for _ in range(n)) + 1) / (n + 1)


def report(slots, trials, which, seed=20261225):
    rng = random.Random(seed)
    out = {"set": which, "note": "development measurement, not an official score", "arms": {}, "versus_A": {}, "slots": len(slots), "trials": len(trials)}
    print(f"== test-time scaling, {which} set: {len(slots)} slots, {len(trials)} trials. DEVELOPMENT MEASUREMENT, not an official score ==")
    base = rate_by_task(trials, "A")
    print(f"{'arm':6s} {'tasks':>5s} {'trials':>6s} {'solved':>6s} {'rate':>6s} {'95% (tasks resampled)':>22s} {'short':>9s} {'medium':>9s} {'long':>9s} {'slot h':>7s} {'solved/GPU h (device)':>21s} {'(attributed)':>12s} {'gen tok/trial':>13s}")
    for arm in ARMS:
        ts = [t for t in trials if t["arm"] == arm]
        if not ts:
            continue
        r = rate_by_task(trials, arm)
        lo, hi = boot(list(r.values()), rng)
        solved = sum(t["solved"] for t in ts)
        slot_h = sum(s["slot_wall_s"] for s in slots if s["arm"] == arm) / 3600
        gk = [t["gpu_s"] for t in ts if t["gpu_s"] is not None]
        attr_h = sum(gk) / 3600 if len(gk) == len(ts) else None
        st = {}
        for s in ("short", "medium", "long"):
            x = [t for t in ts if t["stratum"] == s]
            st[s] = (sum(t["solved"] for t in x), len(x))
        gen = [t["generated"] for t in ts if t["generated"] is not None]
        a = {"tasks": len(r), "trials": len(ts), "solved": solved, "rate": sum(r.values()) / len(r), "ci95": [lo, hi], "by_stratum": st, "slot_hours": round(slot_h, 2),
             "solved_per_device_hour": round(solved / slot_h, 3) if slot_h else None, "solved_per_attributed_gpu_hour": round(solved / attr_h, 3) if attr_h else None,
             "generated_per_trial": round(sum(gen) / len(gen)) if gen else None, "no_reward": sorted(t["task"] for t in ts if t["no_reward"]),
             "fallbacks": sorted({f"{t['task']}: {t['fallback']}" for t in ts if t.get("fallback")}),
             "solved_tasks": sorted({(t["task"], t["expert_hours"]) for t in ts if t["solved"]}, key=lambda x: (x[1] or 0, x[0])),
             "max_expert_hours_solved": max((t["expert_hours"] or 0 for t in ts if t["solved"]), default=None)}
        out["arms"][arm] = a
        print(f"{arm:6s} {a['tasks']:5d} {a['trials']:6d} {solved:6d} {a['rate']:6.3f} {f'{lo:.3f} .. {hi:.3f}':>22s} " + " ".join(f"{st[s][0]:3d}/{st[s][1]:<5d}" for s in ("short", "medium", "long")) +
              f" {slot_h:7.2f} {str(a['solved_per_device_hour']):>21s} {str(a['solved_per_attributed_gpu_hour']):>12s} {str(a['generated_per_trial']):>13s}")
    tests = []
    for arm in ARMS[1:]:
        r = rate_by_task(trials, arm)
        common = sorted(set(r) & set(base))
        if not common:
            continue
        d = [r[t] - base[t] for t in common]
        lo, hi = boot(d, rng)
        p = signflip(d, rng)
        meta = {t["task"]: t for t in trials}
        new = [(t, meta[t]["expert_hours"], meta[t]["stratum"]) for t in common if r[t] > 0 and base[t] == 0]
        lost = [(t, meta[t]["expert_hours"], meta[t]["stratum"]) for t in common if r[t] == 0 and base[t] > 0]
        v = {"tasks": len(common), "difference": sum(d) / len(d), "ci95": [lo, hi], "p_signflip": p, "solved_only_by_arm": new, "solved_only_by_A": lost}
        out["versus_A"][arm] = v
        if arm in ("B", "C", "D"):
            tests.append((p, arm))
    tests.sort()
    run = 0.0
    for i, (p, arm) in enumerate(tests):                         # Holm over the registered comparisons B, C, D against A
        run = max(run, min(1.0, p * (len(tests) - i)))
        out["versus_A"][arm]["p_holm"] = run
    print("\nagainst A on the same tasks (difference of per-task success rates; sign-flip test; Holm over B, C, D):")
    for arm, v in out["versus_A"].items():
        claim = "RAISES the success rate" if v.get("p_holm", 1) < 0.05 and v["ci95"][0] > 0 else "LOWERS the success rate" if v.get("p_holm", 1) < 0.05 and v["ci95"][1] < 0 else "no difference detectable at this sample size"
        print(f"  {arm:5s} {v['tasks']:3d} tasks  {100 * v['difference']:+6.1f} points  95% {100 * v['ci95'][0]:+.1f} .. {100 * v['ci95'][1]:+.1f}  p {v['p_signflip']:.3f}" +
              (f"  Holm {v['p_holm']:.3f}  -> {claim}" if "p_holm" in v else "  (descriptive)"))
        print(f"        solved by {arm} and never by A: " + (", ".join(f"{t} ({h:g} h, {s})" for t, h, s in v["solved_only_by_arm"]) or "none"))
        print(f"        solved by A and never by {arm}: " + (", ".join(f"{t} ({h:g} h, {s})" for t, h, s in v["solved_only_by_A"]) or "none"))
    for arm in ("B", "Bself"):                                   # the arm's own records: what the selection had and how its verdict related to the outcome
        ts = [t for t in trials if t["arm"] == arm and "candidates" in t]
        if not ts:
            continue
        vs = [v for t in ts for v in t["verdicts"]]
        cal = {}
        for t in ts:
            c = cal.setdefault(str(t.get("chosen_verdict")), [0, 0])
            c[0] += t["solved"]; c[1] += 1
        d = {"trials_with_selection": len(ts), "no_candidate": sum(t["candidates"] == 0 for t in ts), "several_different_candidates": sum(t["groups"] > 1 for t in ts),
             "verdicts": {v: vs.count(v) for v in sorted(set(vs), key=str)}, "readable_verdict_share": round(sum(v in ("PASS", "FAIL") for v in vs) / len(vs), 3) if vs else None,
             "solved_by_verdict_of_merged_candidate": {k: f"{v[0]}/{v[1]}" for k, v in cal.items()}}
        out.setdefault("selection", {})[arm] = d
        print(f"  {arm} selection: {json.dumps(d)}")
    for arm, a in out["arms"].items():
        if a["no_reward"] or a["fallbacks"]:
            print(f"  {arm}: trials without a recorded reward (counted as not solved): {a['no_reward'] or 'none'}; fallbacks: {a['fallbacks'] or 'none'}")
    return out


def selftest():
    root = tempfile.mkdtemp(prefix="tts_report_selftest_")
    sets = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "benchmarks", "terminal_bench", "tts_sets.json")))
    tasks = sets["evaluation_first24"]
    rng = random.Random(1)
    p = {t: rng.choice((0.0, 0.0, 0.1, 0.5, 0.9)) for t in tasks}
    for arm, gain in (("A", 0.0), ("B", 0.35), ("C", 0.0)):
        for b in range(0, len(tasks), 4):
            d = os.path.join(root, f"tts_e{b // 4 + 1:02d}_{arm}")
            os.makedirs(d)
            json.dump({"slot": f"e{b // 4 + 1:02d}_{arm}", "arm": arm, "slot_wall_s": 4000}, open(os.path.join(d, "slot.json"), "w"))
            with open(os.path.join(d, "trials.csv"), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["task", "trial", "reward", "led_gpu_row_share_s", "led_generated", "led_prefill"])
                w.writeheader()
                for t in tasks[b:b + 4]:
                    w.writerow({"task": t, "trial": t + "__x", "reward": float(rng.random() < min(1, p[t] + gain)), "led_gpu_row_share_s": 900, "led_generated": 50000, "led_prefill": 200000})
                    if arm == "B":
                        os.makedirs(os.path.join(d, "harbor", t + "__x", "agent"))
                        json.dump({"arm": "B", "fallback": None, "totals": {"attempts": 4, "verification_rounds": 2, "switches": 0}, "budget": {"wall_used_s": 3500},
                                   "selection": {"chosen_verdict": "PASS", "candidates": [{"n_changes": 1, "signature": "a", "verdict": "PASS"}, {"n_changes": 2, "signature": "b", "verdict": "unknown"},
                                                                                          {"n_changes": 0, "signature": "c"}]}}, open(os.path.join(d, "harbor", t + "__x", "agent", "housho_tts.json"), "w"))
    print("SYNTHETIC DATA (selftest): the numbers below mean nothing.")
    out = report(*load(root, "evaluation"), "evaluation")
    ok = out["selection"]["B"]["readable_verdict_share"] == 0.5 and out["selection"]["B"]["several_different_candidates"] == 24 and out["arms"]["A"]["trials"] == 24 and out["versus_A"]["B"]["difference"] > 0 and "p_holm" in out["versus_A"]["B"] and out["arms"]["A"]["slot_hours"] == round(6 * 4000 / 3600, 2)
    print("selftest:", "ok" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?")
    ap.add_argument("--set", default="evaluation", choices=["evaluation", "development"])
    ap.add_argument("--json")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(selftest())
    res = report(*load(a.root, a.set), a.set)
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1, default=str)
