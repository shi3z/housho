#!/usr/bin/env python3
"""What an agent did before it ran out of budget, from its own command trace (never from the verifier).

usage: failure_analysis.py <job dir> [<job dir> ...]     writes <job dir>/failure_analysis.{csv,md}
Reads harbor/<trial>/agent/housho_session.json: the commands the agent ran in its container, their exit codes and
the head of their output, and the runtime's counters. The grading tests and their results are not read.
Every column is a heuristic over shell commands; the rules are in the code below and in docs/failure-analysis.md."""
import csv, glob, json, os, re, sys

WRITE = re.compile(r"printf %s '[A-Za-z0-9+/=]{8,}'|cat\s*>+\s*\S+\s*<<|\btee\b|\bsed -i\b|\bpatch\b|git apply|>\s*/(app|workspace|root|home)\S+\.\w+")
PROBE = re.compile(r"^(mkdir -p \"\$\(dirname|test -f '|stat -c '%s %Y')")      # the runtime's own file plumbing
TEST = re.compile(r"\bpytest\b|\bunittest\b|\bctest\b|make\s+(test|check)|cargo test|go test|npm (run )?test|bun test|lake build|\blean\b|\./[\w./-]*test[\w.-]*|python3? \S*test\S*\.py|g\+\+ .*&&\s*\./|gcc .*&&\s*\./|\./a\.out|python3? (-c|-|\S+\.py)")
PYTEST = re.compile(r"(\d+) passed|(\d+) failed|(\d+) error")
def norm_err(s):
    s = re.sub(r"0x[0-9a-f]+|\d+", "N", s or "")
    lines = [l.strip() for l in s.splitlines() if re.search(r"error|Error|Traceback|FAILED|No such file|not found|undefined|cannot|Exception", l)]
    return (lines[-1] if lines else s.strip()[-120:])[:160]

def analyse(path):
    d = json.load(open(path)); r = d.get("result", {}); tr = d.get("trace", [])
    wall = float(r.get("wall_s") or 0) or 1.0
    own = [e for e in tr if not PROBE.search(e["command"])]
    writes = [e for e in own if WRITE.search(e["command"])]
    tests = [e for e in own if TEST.search(e["command"]) and not WRITE.search(e["command"].split("&&")[0][:40])]
    # pass counts the agent itself saw (pytest-style summaries in the output head only)
    series = []
    for e in tests:
        p = f = 0; hit = False
        for m in PYTEST.finditer(e.get("output_head", "")):
            hit = True; p += int(m.group(1) or 0); f += int(m.group(2) or 0) + int(m.group(3) or 0)
        if hit: series.append((round(e["t"]), p, f))
    reads = {}
    for e in tr:
        m = re.match(r"test -f '([^']+)' && head -c", e["command"])
        if m: reads[m.group(1)] = reads.get(m.group(1), 0) + 1
    errs = {}
    for e in own:
        if e.get("exit_code", 0) != 0:
            k = norm_err(e.get("output_head", "")); errs[k] = errs.get(k, 0) + 1
    rep = {k: v for k, v in errs.items() if v >= 3}
    last_w = max((e["t"] for e in writes), default=None); first_w = min((e["t"] for e in writes), default=None)
    t_end = max((e["t"] for e in tr), default=0.0); t0 = t_end - wall if t_end > wall else 0.0
    rel = lambda t: None if t is None else round(max(0.0, min(1.0, (t - t0) / wall)), 2)
    sec = lambda t: None if t is None else round(max(0.0, t - t0))
    first_c = min((e["t"] for e in tests), default=None)
    gaps = sorted((b["t"] - a["t"] for a, b in zip(tr, tr[1:])), reverse=True)
    gen = float(r.get("generated_tokens") or 0) or 1.0
    row = {"status": r.get("status"), "turns": r.get("turns"), "generated_tokens": int(gen), "tok_s_this_agent": round(gen / wall, 1),
           "commands": len(own), "wrote_code": int(bool(writes)), "write_commands": len(writes), "first_write_at": rel(first_w), "last_write_at": rel(last_w),
           "first_write_s": sec(first_w), "first_check_s": sec(first_c), "commands_per_1000_generated": round(1000.0 * len(own) / gen, 2), "think_tokens": r.get("think_tokens"),
           "think_long_turns": r.get("think_long_turns"), "gpu_share_s": round(float(r.get("llm_s") or 0)),
           "ran_own_checks": int(bool(tests)), "check_commands": len(tests), "check_nonzero_exit": sum(e.get("exit_code", 0) != 0 for e in tests),
           "pytest_series": " ".join(f"{p}/{p+f}@{t}s" for t, p, f in series[-6:]),
           # fetches include the runtime re-reading files to rebuild its file pages after a compaction: not the agent's decisions
           "files_fetched": len(reads), "file_fetches_incl_runtime": sum(reads.values()), "most_fetched_file_times": max(reads.values(), default=0),
           "agent_rereads_after_paging_out": r.get("rereads"), "reread_chars": r.get("reread_chars"), "failed_commands": sum(errs.values()), "same_error_3x_kinds": len(rep), "same_error_max_repeat": max(errs.values(), default=0),
           "think_share": round(float(r.get("think_tokens") or 0) / gen, 2), "think_closes": r.get("think_closes"), "think_loops": r.get("think_loops"), "cutoffs": r.get("cutoffs"),
           "discarded_tokens": int(float(r.get("tok_discard") or 0)), "stalls": r.get("stalls"), "compactions": r.get("compactions"), "memory_calls": r.get("mem_calls"),
           "prompt_tokens_memory_results": r.get("pf_mem"), "rebuild_s": round(float(r.get("rebuild_s") or 0)), "tool_s": round(float(r.get("exec_s") or 0)),
           "longest_gap_between_commands_s": round(gaps[0]) if gaps else None}
    # one label, by fixed rules, in this order
    if not writes: row["class"] = "no code written"
    elif row["think_share"] >= 0.6 and len(own) < 20: row["class"] = "mostly deliberation, few actions"
    elif not tests: row["class"] = "code written, never checked"
    elif row["same_error_max_repeat"] >= 4: row["class"] = "repeating one error"
    elif (rel(last_w) or 0) < 0.6: row["class"] = "stopped changing code before 60 % of the time"
    else: row["class"] = "still writing and checking at the limit"
    return row

for job in sys.argv[1:]:
    rows = []
    for p in sorted(glob.glob(os.path.join(job, "harbor", "*", "agent", "housho_session.json"))):
        try: row = analyse(p)
        except Exception as e: row = {"class": f"unreadable trace: {e}"}
        rows.append({"task": os.path.basename(os.path.dirname(os.path.dirname(p))).rsplit("__", 1)[0], **row})
    if not rows: continue
    keys = []
    for r in rows:
        for k in r:
            if k not in keys: keys.append(k)
    with open(os.path.join(job, "failure_analysis.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
    with open(os.path.join(job, "failure_analysis.md"), "w") as fh:
        fh.write("| Quantity | " + " | ".join(r["task"] for r in rows) + " |\n|---|" + "---|" * len(rows) + "\n")
        for k in keys[1:]: fh.write(f"| {k} | " + " | ".join(str(r.get(k, "")) for r in rows) + " |\n")
    print(open(os.path.join(job, "failure_analysis.md")).read())
