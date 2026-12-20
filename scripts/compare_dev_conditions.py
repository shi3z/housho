#!/usr/bin/env python3
"""Side-by-side table of development conditions run with scripts/dev_opt_chain.sh.

usage: compare_dev_conditions.py <out dir> <label=job dir> [<label=job dir> ...]
Writes <out dir>/comparison.csv, comparison.md and prefill_by_kind.png. Development runs only (tasks used for tuning)."""
import csv, json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = sys.argv[1]; os.makedirs(out, exist_ok=True)
conds = []
for a in sys.argv[2:]:
    label, d = a.split("=", 1)
    s = json.load(open(os.path.join(d, "summary.json")))
    rows = list(csv.DictReader(open(os.path.join(d, "trials.csv"))))
    def stat(name):
        p = os.path.join(d, name)
        return json.load(open(p)) if os.path.exists(p) else {}
    st1 = stat("stats_after.json"); tel = stat("telemetry_summary.json")
    u = s.get("useful_throughput", {}); k = u.get("prefill_by_kind", {})
    mem = st1.get("memory") or {}
    ends = {}
    for r in rows: ends[r.get("status") or r.get("exception") or "?"] = ends.get(r.get("status") or r.get("exception") or "?", 0) + 1
    again = k.get("again: compaction rebuild", 0) + k.get("again: answer after dropping deliberation", 0) + k.get("again: thought fork", 0)
    pre = u.get("prefill_tokens", 0)
    f = lambda key: sum(float(r.get(key) or 0) for r in rows)
    busy = (tel.get("busy") or {})
    conds.append({"condition": label, "job": os.path.basename(d.rstrip("/")), "tasks": len(rows), "solved": s.get("solved"),
                  "ended": "; ".join(f"{v} {k2}" for k2, v in sorted(ends.items())), "agent_s_mean": round(f("agent_s") / max(1, len(rows)), 1),
                  "generated_tokens": s.get("generated_tokens"), "generated_tok_s_wall": u.get("total_tok_s_wall"), "effective_tok_s_wall": u.get("effective_tok_s_wall"),
                  "turns": int(f("turns")), "prefill_tokens": pre, "recomputed_prefill_tokens": again, "recomputed_share": round(again / pre, 3) if pre else None,
                  "compactions": int(f("compactions")), "new_tool_output": k.get("new: tool output"), "new_memory_results": k.get("new: memory and experience results"),
                  "new_initial": k.get("new: initial"), "reused_from_snapshots": k.get("reused from snapshots (not evaluated)"),
                  "kv_evictions": mem.get("evictions"), "kv_auto_evictions": mem.get("auto_evictions"), "kv_restores": mem.get("restores"),
                  "kv_gib_to_host": round((mem.get("bytes_to_host") or 0) / 2**30, 2), "kv_gib_to_gpu": round((mem.get("bytes_to_gpu") or 0) / 2**30, 2),
                  "host_pinned_gib": round((mem.get("host_pinned_bytes") or 0) / 2**30, 2), "positions_restored_from_host": int((mem.get("bytes_to_gpu") or 0) / (mem.get("page_bytes") or 1769472) * 64), "rebuild_s": (lambda q: round(sum(float(r.get("rebuild_s") or 0) for r in csv.DictReader(open(q)))) if os.path.exists(q) else None)(os.path.join(d, "failure_analysis.csv")), "mem_waits": st1.get("mem_waits"),
                  "vram_mib_max": s.get("vram_process_mib_max"), "gpu_busy_hours": s.get("gpu_busy_hours"), "energy_wh": s.get("energy_wh"),
                  "temp_c_busy": busy.get("temp_c"), "clock_mhz_busy": busy.get("sm_clock_mhz"), "mean_active_batch": u.get("mean_active_batch"), "ms_per_step": u.get("ms_per_step"),
                  "_kinds": k})
keys = [k for k in conds[0] if not k.startswith("_")]
with open(os.path.join(out, "comparison.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore"); w.writeheader(); w.writerows(conds)
with open(os.path.join(out, "comparison.md"), "w") as fh:
    fh.write("| Quantity | " + " | ".join(c["condition"] for c in conds) + " |\n|---|" + "---|" * len(conds) + "\n")
    for k in keys[2:]: fh.write(f"| {k} | " + " | ".join(str(c[k]) for c in conds) + " |\n")
# prompt tokens by kind, stacked: new information (one hue) against recomputation (another)
parts = [("new: initial", "#9cc3ef"), ("new: tool output", "#5b9be0"), ("new: memory and experience results", "#2a78d6"),
         ("other (turn markers, notices)", "#c9ced6"), ("again: compaction rebuild", "#d9772b"), ("again: answer after dropping deliberation", "#eda56b"),
         ("again: thought fork", "#f3c9a4")]
fig, ax = plt.subplots(figsize=(8, 1.0 + 0.7 * len(conds)), dpi=150)
for i, c in enumerate(conds[::-1]):
    left = 0
    for name, col in parts:
        v = c["_kinds"].get(name, 0) / 1000
        ax.barh(i, v, left=left, color=col, edgecolor="white", linewidth=1.5, height=0.6, label=name if i == 0 else None)
        left += v
    ax.text(left + 2, i, f"{left:,.0f}k", va="center", fontsize=9, color="#1f2430")
ax.set_yticks(range(len(conds))); ax.set_yticklabels([c["condition"] for c in conds[::-1]])
ax.set_xlabel("Prompt tokens evaluated (thousands): blue = new information, orange = evaluated again")
for sp in ("top", "right"): ax.spines[sp].set_visible(False)
ax.legend(fontsize=7, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.35))
fig.tight_layout(); fig.savefig(os.path.join(out, "prefill_by_kind.png"), bbox_inches="tight")
print(open(os.path.join(out, "comparison.md")).read())
