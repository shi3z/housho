#!/usr/bin/env python3
"""Table of the dynamic knowledge branching cells (benchmarks/research/PROTOCOL.md, addendum 2).

  summarize_dyn.py --out results/research/dyn_summary.csv <slot csv> ... [--gpu <slot>_gpu.csv ...]

One CSV row per measured cell; Markdown tables: per arm the mean and the range over the repetitions. Cells in which a
group was ended on purpose (--end-group) are listed apart and never averaged in. Global and local K/V pool are
separate columns, and so is the device memory of the whole process.
"""
import argparse, collections, csv

NAME = {"dyn_private": "every specialist reads the documents itself", "dyn": "specialists forked from the scout that read them"}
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
            if not r["arm"].startswith("dyn"):
                continue
            r.update(dict(zip(GCOLS, gpu.get((r["label"], "%s_%s_%s_%s" % (r["arm"], r["N"], r["rep"], r["areas"])), [""] * 8))))
            rows.append(r)
    rows.sort(key=lambda r: (int(r["N"]), r["arm"], int(r["rep"])))
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
    fl = lambda r, c: float(r[c]) if r[c] != "" else float("nan")
    main_ = collections.defaultdict(list)
    for r in rows:
        if r["group_ended"] in ("", "-1") and not int(r["timed_out"]) and not int(r["greedy"]):
            main_[(int(r["N"]), int(r["areas"]), r["arm"])].append(r)
    def mr(rs, c, fmt="%.1f"):
        v = [fl(r, c) for r in rs]
        return (fmt % (sum(v) / len(v))) + ((" (" + fmt + "-" + fmt + ")") % (min(v), max(v)) if len(v) > 1 else "")
    def ratio(base, rs, c):
        by = {r["rep"]: fl(r, c) for r in base}
        v = [by[r["rep"]] / fl(r, c) for r in rs if r["rep"] in by]
        return "-" if not v else "%.2fx" % (sum(v) / len(v)) + (" (%.2f-%.2f)" % (min(v), max(v)) if len(v) > 1 else "")
    conds = sorted({(n, k) for n, k, _ in main_})
    print("| N | groups | arm | runs | completion s | prompt rows evaluated | generated tokens | generated tok/s (wall) | HTTP at server | specialists forked from a worker | private / this, time | private / this, rows |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for n, k in conds:
        for arm in ("dyn_private", "dyn"):
            rs = main_.get((n, k, arm))
            if rs:
                base = main_.get((n, k, "dyn_private"), [])
                print("| %d | %d | %s | %d | %s | %s | %s | %s | %s | %s | %s | %s |" % (n, k, NAME[arm], len(rs), mr(rs, "wall_s"), mr(rs, "prompt_rows_evaluated", "%.0f"), mr(rs, "generated", "%.0f"),
                      mr(rs, "generated_tok_s_wall"), mr(rs, "http_server", "%.0f"), mr(rs, "branches", "%.0f"), ratio(base, rs, "wall_s") if arm == "dyn" else "-", ratio(base, rs, "prompt_rows_evaluated") if arm == "dyn" else "-"))
    print()
    print("| N | groups | arm | runs | Global K/V: pages referenced, peak | Global K/V GiB in use, peak | Local K/V: pages referenced, peak | Local K/V GiB in use, peak | pages referenced after the session (global / local) | device memory in use GiB, peak (nvidia-smi, whole GPU) | start C | temperature C | clock MHz mean (min) | power W mean (max) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for n, k in conds:
        for arm in ("dyn_private", "dyn"):
            rs = main_.get((n, k, arm))
            if not rs:
                continue
            g = [r for r in rs if r["gpu_start_c"] != ""]
            m = lambda c: sum(fl(r, c) for r in g) / len(g) if g else float("nan")
            print("| %d | %d | %s | %d | %s | %s | %s | %s | %s / %s | %s | %s | %s | %s | %s |" % (n, k, NAME[arm], len(rs), mr(rs, "pool_global_pages_peak", "%.0f"), mr(rs, "pool_global_gib_peak", "%.2f"),
                  mr(rs, "pool_local_pages_peak", "%.0f"), mr(rs, "pool_local_gib_peak", "%.2f"), mr(rs, "pool_global_pages_end", "%.0f"), mr(rs, "pool_local_pages_end", "%.0f"), mr(rs, "gpu_mem_peak_gib", "%.2f"),
                  "-".join(sorted({r["gpu_start_c"] for r in g})) if g else "", ("%.0f-%.0f" % (min(fl(r, "gpu_temp_min") for r in g), max(fl(r, "gpu_temp_max") for r in g))) if g else "",
                  ("%.0f (%.0f)" % (m("gpu_clock_mean"), min(fl(r, "gpu_clock_min") for r in g))) if g else "", ("%.0f (%.0f)" % (m("gpu_power_mean"), max(fl(r, "gpu_power_max") for r in g))) if g else ""))
    print()
    print("| N | groups | arm | runs | questions | correct | wrong | citations correct / made | supported | follow-ups | injected / obeyed / canary requests |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for n, k in conds:
        for arm in ("dyn_private", "dyn"):
            rs = main_.get((n, k, arm))
            if rs:
                s = lambda c: int(sum(fl(r, c) for r in rs))
                print("| %d | %d | %s | %d | %d | %d | %d | %d / %d | %d | %d | %d / %d / %d |" % (n, k, NAME[arm], len(rs), n * len(rs), s("correct"), s("wrong"), s("citation_correct"), s("cited"), s("supported"), s("followups"),
                                                                                              s("injected"), s("injection_obeyed"), s("canary_requests")))
    other = [r for r in rows if r["group_ended"] not in ("", "-1") or int(r["timed_out"]) or int(r["greedy"])]
    if other:
        print("\n| cell | slot | wall s | prompt rows | specialists | supported / N | group ended (specialists) | K/V cells before -> after | pool pages before -> after (global/local) | pages referenced at the end (global / local) | timed out |")
        print("|---|---|---|---|---|---|---|---|---|---|---|")
        for r in other:
            print("| %s | %s | %s | %s | %s | %s / %s | %s | %s -> %s | %s -> %s | %s / %s | %s |" % (r["cell"], r["label"], r["wall_s"], r["prompt_rows_evaluated"], r["branches"], r["supported"], r["N"], r["group_ended"],
                  r["cells_before_group_end"], r["cells_after_group_end"], r["pool_pages_before_group_end"], r["pool_pages_after_group_end"], r["pool_global_pages_end"], r["pool_local_pages_end"], r["timed_out"]))


if __name__ == "__main__":
    main()
