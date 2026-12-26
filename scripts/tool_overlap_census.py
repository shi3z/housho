#!/usr/bin/env python3
"""Tool output over time, per agent: how much of what a tool result shows the model was shown to the SAME agent before.
Log analysis only (serve/sN/memory/segments.log through scripts/tool_dedup_census.py's loader); nothing is executed.
An upper bound for any deduplication of tool output over time, by category, BEFORE building anything.

Every shown line (>= 12 bytes after stripping; shorter lines count as "short") of every tool result is put in one class:

  exact_in_context        the whole result is byte-identical to an earlier result of the same call, no compaction between
  exact_after_compaction  ... but a compaction (budget or stall rebuild) lies between: the earlier copy is no longer in
                          the context, so the information is NOT available and nothing may be assumed
  line_in_context         the line appeared in an earlier result of this session and no compaction lies between
  line_after_compaction   the line appeared before, but before the last compaction
  within_result           the line appeared earlier in the same result (log repetition)
  new                     first time

Two narrower counts, what a lossless folding could reach: consecutive_identical_lines (a line equal to the line just
before it, inside one result) and in_context_blocks_of_8_lines (runs of at least 8 consecutive lines that were all shown
before with no compaction between - an upper bound of "lines a-b as in an earlier result" references).

split by the kind of call: file read, read-only command, side-effecting command (the command must always run; only
what is SHOWN could be folded), other tools. Tokens are ESTIMATED as bytes / 3 unless stated.
Only aggregates are printed (counts, tokens): no command text, no output.

usage: tool_overlap_census.py <job dir> [<job dir> ...] [--json out.json]
"""
import collections
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tool_dedup_census as T  # noqa: E402

args = [a for a in sys.argv[1:] if not a.startswith("--")]
out_json = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None
if out_json:
    args.remove(out_json)
CLS = ["exact_in_context", "exact_after_compaction", "line_in_context", "line_after_compaction", "within_result", "short", "new"]
KINDS = ["file read", "read-only command", "side-effecting command", "other tool"]
res = {}
for job in args:
    sessions = T.load_job(job)
    tokens = collections.Counter()
    calls = collections.Counter()
    extra = collections.Counter()
    for s in sessions:
        comp = s["comp_t"]
        epoch = lambda t: sum(1 for c in comp if c <= t)          # number of compactions before t
        seen_line = {}                                           # line hash -> epoch of its last showing
        seen_call = {}                                           # (call key, result hash) -> epoch
        for c in sorted(s["calls"], key=lambda c: c["t_res"]):
            if c["kind"] == "error" or c["refused"]:
                continue
            kind = "file read" if c["name"] == "read_file" else "read-only command" if (c["name"] == "run" and c["ro"] == "ro") or c["name"] == "list_dir" else \
                "side-effecting command" if c["name"] in ("run", "run_background") else "other tool"
            shown = c["shown"]
            e = epoch(c["t_res"])
            ck = (c["key"], hashlib.md5(shown).digest())
            calls[kind] += 1
            if ck in seen_call and len(shown) >= 12:
                cls = "exact_in_context" if seen_call[ck] == e else "exact_after_compaction"
                tokens[(kind, cls)] += len(shown) / 3.0
                calls[(kind, cls)] += 1
                seen_call[ck] = e
                for line in shown.split(b"\n"):
                    if len(line.strip()) >= 12:
                        seen_line[hashlib.md5(line.strip()).digest()] = e
                continue
            seen_call[ck] = e
            here = set()
            prev, run, run_tok = None, 0, 0.0                    # consecutive identical lines; runs of in-context lines
            def close_run():
                if run >= 8:
                    extra[(kind, "in_context_blocks_of_8_lines")] += run_tok
            for line in shown.split(b"\n"):
                st = line.strip()
                n = (len(line) + 1) / 3.0
                if len(st) < 12:
                    tokens[(kind, "short")] += n
                    continue
                h = hashlib.md5(st).digest()
                if h == prev:
                    extra[(kind, "consecutive_identical_lines")] += n
                prev = h
                if h not in here and h in seen_line and seen_line[h] == e:
                    run, run_tok = run + 1, run_tok + n
                else:
                    close_run()
                    run, run_tok = 0, 0.0
                if h in here:
                    tokens[(kind, "within_result")] += n
                elif h in seen_line:
                    tokens[(kind, "line_in_context" if seen_line[h] == e else "line_after_compaction")] += n
                else:
                    tokens[(kind, "new")] += n
                here.add(h)
            close_run()
            for h in here:
                seen_line[h] = e
    total = sum(tokens.values())
    name = os.path.basename(job.rstrip("/"))
    print(f"\n{name}: {len(sessions)} sessions, {sum(calls[k] for k in KINDS)} tool results, {total:,.0f} shown tokens (ESTIMATED bytes / 3)")
    print("| kind of call | results | " + " | ".join(CLS) + " | all |")
    print("|---|---|" + "---|" * (len(CLS) + 1))
    for k in KINDS:
        row = [tokens[(k, c)] for c in CLS]
        print(f"| {k} | {calls[k]} | " + " | ".join(f"{v:,.0f}" for v in row) + f" | {sum(row):,.0f} |")
    col = [sum(tokens[(k, c)] for k in KINDS) for c in CLS]
    print("| all | " + str(sum(calls[k] for k in KINDS)) + " | " + " | ".join(f"{v:,.0f}" for v in col) + f" | {total:,.0f} |")
    print("| share of shown tokens | | " + " | ".join(f"{100 * v / total:.1f} %" for v in col) + " | 100 % |")
    for x in ("consecutive_identical_lines", "in_context_blocks_of_8_lines"):
        v = [extra[(k, x)] for k in KINDS]
        print(f"of which {x}: {sum(v):,.0f} tokens = {100 * sum(v) / total:.1f} % of shown (" + ", ".join(f"{k} {t:,.0f}" for k, t in zip(KINDS, v)) + ")")
    res[name] = {"extra": {f"{k}/{x}": v for (k, x), v in extra.items()}, "sessions": len(sessions), "shown_tokens_est": total, "by_kind": {k: {c: tokens[(k, c)] for c in CLS} for k in KINDS},
                 "results": {k: calls[k] for k in KINDS}, "exact_results": {f"{k}/{c}": calls[(k, c)] for k in KINDS for c in CLS[:2] if calls[(k, c)]}}
if out_json:
    json.dump(res, open(out_json, "w"), indent=1)
