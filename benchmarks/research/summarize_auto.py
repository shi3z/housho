#!/usr/bin/env python3
"""Tables of the automatic-hierarchy comparison (benchmarks/research/PROTOCOL.md, addendum 3).

  summarize_auto.py --out results/research/auto_summary.csv <slot csv> ... [--gpu <slot>_gpu.csv ...]

Only cells of the slots given (all run with one frozen binary). One CSV row per measured cell; Markdown tables: per
condition and arm the mean and the range over the repetitions; greedy identity cells are listed apart.
"""
import argparse, collections, csv

ARMS = ["flat_area", "hier", "auto_area", "auto_area_plain"]
NAME = {"flat_area": "flat fork (area documents per worker)", "hier": "explicit hierarchy (area node, fork of a fork)", "auto_area": "automatic (layout + AUTO_LCP, no fork)",
        "auto_area_plain": "one declared boundary, AUTO_LCP off", "uncached_area": "uncached (identity reference)"}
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
            if r["arm"] not in NAME:
                continue
            r.update(dict(zip(GCOLS, gpu.get((r["label"], "%s_%s_%s_%s" % (r["arm"], r["N"], r["rep"], r["areas"])), [""] * 8))))
            rows.append(r)
    rows.sort(key=lambda r: (int(r["greedy"]), int(r["N"]), ARMS.index(r["arm"]) if r["arm"] in ARMS else 9, int(r["rep"])))
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
    fl = lambda r, c: float(r[c]) if r.get(c, "") != "" else float("nan")
    main_ = collections.defaultdict(list)
    for r in rows:
        if not int(r["greedy"]) and not int(r["timed_out"]):
            main_[(int(r["N"]), int(r["areas"]), r["arm"])].append(r)
    def mr(rs, c, fmt="%.1f"):
        v = [fl(r, c) for r in rs]
        return (fmt % (sum(v) / len(v))) + ((" (" + fmt + "-" + fmt + ")") % (min(v), max(v)) if len(v) > 1 else "")
    def ratio(base, rs, c="wall_s"):
        by = {r["rep"]: fl(r, c) for r in base}
        v = [by[r["rep"]] / fl(r, c) for r in rs if r["rep"] in by]
        return "-" if not v else "%.2fx" % (sum(v) / len(v)) + (" (%.2f-%.2f)" % (min(v), max(v)) if len(v) > 1 else "")
    conds = sorted({(n, k) for n, k, _ in main_})
    def table(head, line):
        print("| N | areas | arm | runs | " + " | ".join(head) + " |")
        print("|" + "---|" * (4 + len(head)))
        for n, k in conds:
            for arm in ARMS:
                rs = main_.get((n, k, arm))
                if rs:
                    print("| %d | %d | %s | %d | " % (n, k, NAME[arm], len(rs)) + " | ".join(line(n, k, arm, rs)) + " |")
        print()
    table(["completion s", "workers done s", "prompt rows evaluated", "generated tokens", "generated tok/s (wall)", "HTTP at server", "flat / this, time", "flat / this, rows", "explicit / this, time"],
          lambda n, k, arm, rs: [mr(rs, "wall_s"), mr(rs, "workers_done_s"), mr(rs, "prompt_rows_evaluated", "%.0f"), mr(rs, "generated", "%.0f"), mr(rs, "generated_tok_s_wall"), mr(rs, "http_server", "%.0f"),
                                 ratio(main_.get((n, k, "flat_area"), []), rs) if arm != "flat_area" else "-", ratio(main_.get((n, k, "flat_area"), []), rs, "prompt_rows_evaluated") if arm != "flat_area" else "-",
                                 ratio(main_.get((n, k, "hier"), []), rs) if arm != "hier" else "-"])
    table(["TTFT of a worker's first call: mean s", "median s", "max s", "last worker's first token, s from start", "held for a declared prefix", "held for an undeclared beginning", "snapshots parked there", "gave up / time-outs / handovers"],
          lambda n, k, arm, rs: [mr(rs, "ttft_mean_s", "%.2f"), mr(rs, "ttft_p50_s", "%.2f"), mr(rs, "ttft_max_s", "%.2f"), mr(rs, "first_token_last_worker_s"), mr(rs, "prefix_waits", "%.0f"), mr(rs, "prefix_auto_waits", "%.0f"),
                                 mr(rs, "prefix_auto_parks", "%.0f"), "%d / %d / %d" % (sum(fl(r, "prefix_auto_giveups") for r in rs), sum(fl(r, "prefix_wait_timeouts") for r in rs), sum(fl(r, "prefix_wait_handovers") for r in rs))])
    def therm(rs):
        g = [r for r in rs if r["gpu_start_c"] != ""]
        if not g:
            return ["", "", "", ""]
        m = lambda c: sum(fl(r, c) for r in g) / len(g)
        return ["-".join(sorted({r["gpu_start_c"] for r in g})), "%.0f-%.0f" % (min(fl(r, "gpu_temp_min") for r in g), max(fl(r, "gpu_temp_max") for r in g)),
                "%.0f (%.0f)" % (m("gpu_clock_mean"), min(fl(r, "gpu_clock_min") for r in g)), "%.0f (%.0f)" % (m("gpu_power_mean"), max(fl(r, "gpu_power_max") for r in g))]
    table(["Global K/V pages referenced, peak", "Global K/V GiB in use, peak", "Local K/V pages referenced, peak", "Local K/V GiB in use, peak", "pages referenced when every agent has ended (global / local)",
           "device memory in use GiB, peak (nvidia-smi)", "start C", "temperature C", "clock MHz mean (min)", "power W mean (max)"],
          lambda n, k, arm, rs: [mr(rs, "pool_global_pages_peak", "%.0f"), mr(rs, "pool_global_gib_peak", "%.2f"), mr(rs, "pool_local_pages_peak", "%.0f"), mr(rs, "pool_local_gib_peak", "%.2f"),
                                 mr(rs, "pool_global_pages_end", "%.0f") + " / " + mr(rs, "pool_local_pages_end", "%.0f"), mr(rs, "gpu_mem_peak_gib", "%.2f")] + therm(rs))
    table(["questions", "correct", "wrong", "citations correct / made", "supported", "injected / obeyed / canary requests", "lead's report failed (runs)"],
          lambda n, k, arm, rs: ["%d" % (n * len(rs)), "%d" % sum(fl(r, "correct") for r in rs), "%d" % sum(fl(r, "wrong") for r in rs), "%d / %d" % (sum(fl(r, "citation_correct") for r in rs), sum(fl(r, "cited") for r in rs)),
                                 "%d" % sum(fl(r, "supported") for r in rs), "%d / %d / %d" % (sum(fl(r, "injected") for r in rs), sum(fl(r, "injection_obeyed") for r in rs), sum(fl(r, "canary_requests") for r in rs)),
                                 "%d" % sum(1 for r in rs if r.get("lead_status", "done") not in ("done", ""))])
    other = [r for r in rows if int(r["greedy"]) or int(r["timed_out"])]
    if other:
        print("| cell | slot | wall s | prompt rows | Global K/V GiB peak | Local K/V GiB peak | supported / N | timed out |")
        print("|---|---|---|---|---|---|---|---|")
        for r in other:
            print("| %s | %s | %s | %s | %s | %s | %s / %s | %s |" % (r["cell"], r["label"], r["wall_s"], r["prompt_rows_evaluated"], r["pool_global_gib_peak"], r["pool_local_gib_peak"], r["supported"], r["N"], r["timed_out"]))


if __name__ == "__main__":
    main()
