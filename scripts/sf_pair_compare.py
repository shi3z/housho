#!/usr/bin/env python3
"""Single flight on against off in real agents: one row per run and the two comparisons of the registered pair design
(results/muse-int/singleflight/README.md). DEVELOPMENT measurements, not official scores.

  (W) equal wall-clock budget: the runs as they are.
  (T) equal generated-token budget: trials whose agent had ended by the time the server had generated T tokens, T = the
      smallest total of the runs compared (arithmetic from the 30 s statistics samples and the trial end times).

Reads only aggregates: <job>/summary.json, <job>/harbor/*/result.json (reward, exception, agent times), <job>_stats.jsonl.
usage: sf_pair_compare.py <dir with the job directories> <job> [<job> ...]
"""
import glob
import json
import os
import sys
from datetime import datetime

base, jobs = sys.argv[1], sys.argv[2:]


def ts(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp() if s else None


def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(q * len(v)))] if v else float("nan")


runs = []
for job in jobs:
    d = os.path.join(base, job)
    if not os.path.exists(os.path.join(d, "summary.json")):
        print(f"{job}: no summary.json (not run yet)")
        continue
    s = json.load(open(os.path.join(d, "summary.json")))
    u = s.get("useful_throughput", {})
    trials = []
    for t in sorted(glob.glob(os.path.join(d, "harbor", "*__*"))):
        try:
            r = json.load(open(os.path.join(t, "result.json")))
        except Exception:
            continue
        a = r.get("agent_execution") or {}
        trials.append({"task": os.path.basename(t).split("__")[0], "reward": ((r.get("verifier_result") or {}).get("rewards") or {}).get("reward"),
                       "exception": (r.get("exception_info") or {}).get("exception_type"), "start": ts(a.get("started_at")), "end": ts(a.get("finished_at"))})
    samples = []
    for line in open(os.path.join(base, job + "_stats.jsonl")):
        if line.startswith("{"):
            try:
                j = json.loads(line)
                samples.append((j.get("uptime_s"), j.get("decode_tokens")))
            except Exception:
                pass
    t0 = min((t["start"] for t in trials if t["start"]), default=None)
    led = s.get("ledger", {})
    pk = u.get("prefill_by_kind", {})
    again = sum(v for k, v in pk.items() if k.startswith("again"))
    dur = [t["end"] - t["start"] for t in trials if t["start"] and t["end"]]
    dur_ok = [t["end"] - t["start"] for t in trials if t["start"] and t["end"] and t["reward"] == 1.0]
    runs.append({"job": job, "arm": "on" if "_on" in job else "off", "trials": len(trials), "solved": sum(1 for t in trials if t["reward"] == 1.0),
                 "timeouts": sum(1 for t in trials if t["exception"] == "AgentTimeoutError"), "other_exceptions": sum(1 for t in trials if t["exception"] not in (None, "AgentTimeoutError")),
                 "wall_s": u.get("wall_s"), "gpu_busy_s": u.get("gpu_busy_s"), "generated": u.get("generated_tokens"), "prefill": u.get("prefill_tokens"),
                 "again_share": again / u["prefill_tokens"] if u.get("prefill_tokens") else None, "snapshot_reused": pk.get("reused from snapshots (not evaluated)"),
                 "solved_per_gpu_h": s.get("solved_per_gpu_hour"), "tok_s_wall": u.get("total_tok_s_wall"), "ms_per_step": u.get("ms_per_step"),
                 "agent_s_mean": sum(dur) / len(dur) if dur else None, "agent_s_p50": pct(dur, 0.5), "agent_s_solved_mean": sum(dur_ok) / len(dur_ok) if dur_ok else None,
                 "queue_s_per_trial": (led.get("queue_s") or {}).get("sum", 0) / max(1, len(trials)), "llm_s_sum": u.get("llm_s_sum"), "tool_wait_s_sum": u.get("tool_wait_s_sum"),
                 "_trials": trials, "_samples": samples, "_t0": t0})
if not runs:
    sys.exit(0)

f = lambda x, n=1: "" if x is None else (f"{x:.{n}f}" if isinstance(x, float) else str(x))
print("\n(W) equal wall-clock budget: the runs as they are. DEVELOPMENT measurements, not official scores.")
print("| run | arm | solved | agent time-outs | wall s | generated | prompt rows | evaluated again % | reused from snapshots | solved / GPU-h | tok/s wall | ms/step | agent time mean / p50 s | of solved, mean s | wait for a pass per trial s |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for r in runs:
    print(f"| {r['job']} | {r['arm']} | {r['solved']} / {r['trials']} | {r['timeouts']} | {f(r['wall_s'], 0)} | {r['generated']} | {r['prefill']} | {f(100 * r['again_share']) if r['again_share'] is not None else ''} | "
          f"{r['snapshot_reused']} | {f(r['solved_per_gpu_h'], 2)} | {f(r['tok_s_wall'])} | {f(r['ms_per_step'])} | {f(r['agent_s_mean'], 0)} / {f(r['agent_s_p50'], 0)} | {f(r['agent_s_solved_mean'], 0)} | {f(r['queue_s_per_trial'])} |")
for arm in ("off", "on"):
    v = [r for r in runs if r["arm"] == arm]
    if v:
        rng = lambda k: f"{sum(r[k] for r in v) / len(v):.1f} ({min(r[k] for r in v):.1f}-{max(r[k] for r in v):.1f})"
        print(f"arm {arm}: {len(v)} run(s); solved {rng('solved')}, time-outs {rng('timeouts')}, generated {rng('generated')}, solved / GPU-h {rng('solved_per_gpu_h')}, wall {rng('wall_s')}")

T = min(r["generated"] for r in runs if r["generated"])
print(f"\n(T) equal generated-token budget: T = {T} tokens (the smallest total). ARITHMETIC from 30 s samples; a trial counts when its agent had ended by then.")
print("| run | arm | time to T s | share of its wall | trials ended by then | solved among them | solved by the end |")
print("|---|---|---|---|---|---|---|")
for r in runs:
    sm = [(u, d) for u, d in r["_samples"] if u is not None and d is not None]
    if not sm or r["_t0"] is None:
        print(f"| {r['job']} | {r['arm']} | no samples | | | | {r['solved']} |")
        continue
    u0, d0 = sm[0]
    # (resolution: one 30 s sample; the harness starts the agents a few seconds after the server)
    tT = next((u for u, d in sm if d >= T), None)     # the server is started for the run: its counters and uptime begin with it
    if tT is None:
        tT = r["wall_s"]
    first_end = min(t["end"] for t in r["_trials"] if t["end"])
    cut = r["_t0"] + tT
    ended = [t for t in r["_trials"] if t["end"] and t["end"] <= cut]
    print(f"| {r['job']} | {r['arm']} | {tT:.0f} | {100 * tT / r['wall_s']:.0f} % | {len(ended)} | {sum(1 for t in ended if t['reward'] == 1.0)} | {r['solved']} |")
print("\nA difference in solved tasks between samples this small is not a difference in reasoning ability, and no difference is not evidence of equality.")
