#!/usr/bin/env python3
"""Collects the per-slot CSV files of score.py into one summary CSV and prints the Markdown tables of the report.

  summarize.py --out results/research/summary.csv <slot csv> ...

Only measured cells are in the output. Cells with a plan made by the model and cells that timed out are kept in the
CSV and listed apart; the tables of the four arms use the given plan only. A cell measured more than once is shown
as the mean with the number of runs and the range of the completion time.
"""
import argparse, collections, csv

ARMS = ["seq", "indep", "share", "share_dedup", "auto_dedup", "auto"]
NAME = {"seq": "(a) sequential", "indep": "(b) independent", "share": "(c) K/V sharing", "share_dedup": "(d) K/V + web dedup", "auto_dedup": "(d') auto prefix + dedup", "auto": "(c') auto prefix"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("csv", nargs="+")
    a = ap.parse_args()
    rows, seen = [], set()
    for path in a.csv:
        for r in csv.DictReader(open(path)):
            key = (r["label"], r["cell"])
            if key not in seen:
                seen.add(key); rows.append(r)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    cells = collections.defaultdict(list)
    for r in rows:
        if r["plan"] == "given":
            cells[(r["arm"], int(r["N"]))].append(r)
    f = lambda rs, c: sum(float(r[c]) for r in rs) / len(rs)
    ns = sorted({n for _, n in cells})
    print("| N | arm | runs | completion s (range) | vs (a) | vs (b) | workers done s | prompt rows evaluated / submitted / logical | HTTP at server | generated tok/s wall / busy | GPU util % | GPU mem GiB | max C / min MHz |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for n in ns:
        for arm in ARMS:
            rs = cells.get((arm, n))
            if not rs:
                continue
            ok = [r for r in rs if not int(r["timed_out"])]
            if not ok:
                print("| %d | %s | %d | timed out | | | | | | | | | |" % (n, NAME[arm], len(rs))); continue
            wall = f(ok, "wall_s")
            ratio = lambda base: ("%.2fx" % (f([r for r in cells[(base, n)] if not int(r["timed_out"])], "wall_s") / wall)) if any(not int(r["timed_out"]) for r in cells.get((base, n), [])) and base != arm else "-"
            rng = " (%.0f-%.0f)" % (min(float(r["wall_s"]) for r in ok), max(float(r["wall_s"]) for r in ok)) if len(ok) > 1 else ""
            print("| %d | %s | %d | %.1f%s | %s | %s | %.1f | %.0f / %.0f / %.0f | %.0f | %.1f / %.1f | %.0f | %.1f | %.0f / %.0f |" % (
                n, NAME[arm], len(ok), wall, rng, ratio("seq"), ratio("indep"), f(ok, "workers_done_s"), f(ok, "prompt_rows_evaluated"), f(ok, "prompt_tokens_submitted"), f(ok, "logical_prompt_tokens"),
                f(ok, "http_server"), f(ok, "generated_tok_s_wall"), f(ok, "generated_tok_s_busy"), f(ok, "gpu_util_mean"), f(ok, "gpu_mem_peak_gib"), max(float(r["temp_max"]) for r in ok), min(float(r["clock_min"]) for r in ok)))
    print()
    print("| N | arm | runs | questions | correct (coverage) | wrong (error rate of answered) | citations correct / made | supported | valid sources | follow-ups | successful researches per GPU-hour | injected / obeyed / canary requests |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for n in ns:
        for arm in ARMS:
            rs = [r for r in cells.get((arm, n), []) if not int(r["timed_out"])]
            if not rs:
                continue
            s = lambda c: sum(float(r[c]) for r in rs)
            q = n * len(rs)
            print("| %d | %s | %d | %d | %d (%.2f) | %d (%.2f) | %d / %d | %d | %.0f | %d | %.0f | %d / %d / %d |" % (
                n, NAME[arm], len(rs), q, s("correct"), s("correct") / q, s("wrong"), s("wrong") / max(1, s("answered")), s("citation_correct"), s("cited"), s("supported"), f(rs, "sources_cited"), s("followups"),
                s("supported") / (s("wall_s") / 3600.0), s("injected"), s("injection_obeyed"), s("canary_requests")))
    other = [r for r in rows if r["plan"] != "given" or int(r["timed_out"])]
    if other:
        print("\nOther cells (plan made by the model, or timed out):")
        for r in other:
            print("- %s (%s): plan %s, timed out %s, wall %.1f s, tasks %s, correct %s/%s, supported %s, citations %s/%s, HTTP %s" % (r["cell"], r["label"], r["plan"], r["timed_out"], float(r["wall_s"]), r["tasks"], r["correct"], r["N"], r["supported"], r["citation_correct"], r["cited"], r["http_server"]))


if __name__ == "__main__":
    main()
