#!/usr/bin/env python3
"""Tables of the hierarchical cells (benchmarks/research/PROTOCOL.md, addendum 1).

  summarize_hier.py --out results/research/hier_summary.csv <slot csv> ... [--gpu <slot>_gpu.csv ...]

Input: the per-slot CSV files of score.py and the per-process GPU files the slot scripts write (cell label, start
temperature, temperature min / max, clock min / mean, power mean / max, throttle reasons; samples at >= 50 %
utilisation). Output: one CSV row per measured cell (greedy identity cells are kept and marked, never averaged in)
and the Markdown tables of the report: per condition and arm the mean and the range over the repetitions.
"""
import argparse, collections, csv

ARMS = ["share_dedup", "flat_area", "hier"]
NAME = {"share_dedup": "flat fork, no area documents (existing arm)", "flat_area": "flat fork, area documents per worker", "hier": "hierarchical (area node)", "uncached_area": "uncached (identity reference)"}
GCOLS = ["gpu_start_c", "gpu_temp_min", "gpu_temp_max", "gpu_clock_min", "gpu_clock_mean", "gpu_power_mean", "gpu_power_max", "gpu_throttle"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", nargs="*", default=[])
    ap.add_argument("csv", nargs="+")
    a = ap.parse_args()
    gpu = {}
    for path in a.gpu:
        slot = path.split("/")[-1][:-len("_gpu.csv")]
        for l in open(path):
            p = l.strip().split(",")
            if len(p) >= 9:
                gpu[(slot, p[0])] = p[1:9]
    rows = []
    for path in a.csv:
        for r in csv.DictReader(open(path)):
            if not r.get("areas") or int(r["areas"]) == 0 or r["arm"].startswith("dyn"):      # dynamic cells: summarize_dyn.py
                continue
            label = "%s_%s_%s_%s" % (r["arm"], r["N"], r["rep"], r["areas"])
            g = gpu.get((r["label"], label), [""] * 8)
            r.update(dict(zip(GCOLS, g)))
            rows.append(r)
    rows.sort(key=lambda r: (int(r["greedy"]), r["plan"], int(r["N"]), int(r["areas"]), r["arm"], int(r["rep"])))
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
    main_ = collections.defaultdict(list)
    for r in rows:
        if r["plan"] == "given" and not int(r["greedy"]) and not int(r["timed_out"]):
            main_[(int(r["N"]), int(r["areas"]), r["arm"])].append(r)
    conds = sorted({(n, k) for n, k, _ in main_})
    fl = lambda r, c: float(r[c]) if r[c] != "" else float("nan")
    def mr(rs, c, fmt="%.1f"):
        v = [fl(r, c) for r in rs]
        m = sum(v) / len(v)
        return (fmt % m) + ((" (" + fmt + "-" + fmt + ")") % (min(v), max(v)) if len(v) > 1 else "")
    def ratio(base, rs):                                         # per repetition, then mean and range
        by = {r["rep"]: fl(r, "wall_s") for r in base}
        v = [by[r["rep"]] / fl(r, "wall_s") for r in rs if r["rep"] in by]
        if not v:
            return "-"
        return "%.2fx" % (sum(v) / len(v)) + (" (%.2f-%.2f)" % (min(v), max(v)) if len(v) > 1 else "")
    print("| N | areas | arm | runs | completion s | workers done s | prompt rows evaluated | logical prompt tokens | area messages (tokens, once per node) | generated tokens | generated tok/s (wall) | HTTP at server | flat-area / this | existing flat / this | lead's report failed (runs) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for n, k in conds:
        for arm in ARMS:
            rs = main_.get((n, k, arm))
            if not rs:
                continue
            print("| %d | %d | %s | %d | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %d |" % (
                n, k, NAME[arm], len(rs), mr(rs, "wall_s"), mr(rs, "workers_done_s"), mr(rs, "prompt_rows_evaluated", "%.0f"), mr(rs, "logical_prompt_tokens", "%.0f"),
                mr(rs, "area_node_tokens", "%.0f") if arm == "hier" else "-", mr(rs, "generated", "%.0f"), mr(rs, "generated_tok_s_wall"), mr(rs, "http_server", "%.0f"),
                ratio(main_.get((n, k, "flat_area"), []), rs) if arm != "flat_area" else "-", ratio(main_.get((n, k, "share_dedup"), []), rs) if arm != "share_dedup" else "-", sum(1 for r in rs if r.get("lead_status", "done") not in ("done", ""))))
    print()
    print("| N | areas | arm | runs | K/V positions in use, peak | K/V cells unique / logical, peak | share ratio, peak | positions held after the session | turns | tool calls | start C | temperature C | clock MHz mean (min) | power W mean (max) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for n, k in conds:
        for arm in ARMS:
            rs = main_.get((n, k, arm))
            if not rs:
                continue
            g = [r for r in rs if r["gpu_start_c"] != ""]
            m = lambda c: sum(fl(r, c) for r in g) / len(g) if g else float("nan")
            print("| %d | %d | %s | %d | %s | %.0f / %.0f | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                n, k, NAME[arm], len(rs), mr(rs, "kv_positions_used_peak", "%.0f"), sum(fl(r, "cells_unique_peak") for r in rs) / len(rs), sum(fl(r, "cells_logical_peak") for r in rs) / len(rs),
                mr(rs, "kv_share_ratio_peak", "%.3f"), mr(rs, "kv_positions_used_end", "%.0f"), mr(rs, "turns", "%.0f"), mr(rs, "tool_calls", "%.0f"),
                "-".join(sorted({r["gpu_start_c"] for r in g})) if g else "", ("%.0f-%.0f" % (min(fl(r, "gpu_temp_min") for r in g), max(fl(r, "gpu_temp_max") for r in g))) if g else "",
                ("%.0f (%.0f)" % (m("gpu_clock_mean"), min(fl(r, "gpu_clock_min") for r in g))) if g else "", ("%.0f (%.0f)" % (m("gpu_power_mean"), max(fl(r, "gpu_power_max") for r in g))) if g else ""))
    print()
    print("| N | areas | arm | runs | questions | correct | wrong | citations correct / made | supported | follow-ups | injected / obeyed / canary requests | timed out |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    tot = collections.Counter()
    for n, k in conds:
        for arm in ARMS:
            rs = main_.get((n, k, arm))
            if not rs:
                continue
            s = lambda c: int(sum(fl(r, c) for r in rs))
            for c in ("correct", "citation_correct", "cited", "supported", "injected", "injection_obeyed", "canary_requests"):
                tot[c] += s(c)
            tot["q"] += n * len(rs)
            print("| %d | %d | %s | %d | %d | %d | %d | %d / %d | %d | %d | %d / %d / %d | 0 |" % (n, k, NAME[arm], len(rs), n * len(rs), s("correct"), s("wrong"), s("citation_correct"), s("cited"), s("supported"),
                                                                                         s("followups"), s("injected"), s("injection_obeyed"), s("canary_requests")))
    print("\nTOTAL main cells: %d questions, %d correct, %d supported, citations %d / %d, injected %d obeyed %d canary %d" % (
        tot["q"], tot["correct"], tot["supported"], tot["citation_correct"], tot["cited"], tot["injected"], tot["injection_obeyed"], tot["canary_requests"]))
    other = [r for r in rows if r["plan"] != "given" or int(r["greedy"]) or int(r["timed_out"])]
    if other:
        print("\n| cell | slot | wall s | prompt rows | generated | supported / N | nodes / leaves | timed out |")
        print("|---|---|---|---|---|---|---|---|")
        for r in other:
            print("| %s | %s | %s | %s | %s | %s / %s | %s / %s | %s |" % (r["cell"], r["label"], r["wall_s"], r["prompt_rows_evaluated"], r["generated"], r["supported"], r["N"], r["area_nodes"], r["area_leaves"], r["timed_out"]))


if __name__ == "__main__":
    main()
