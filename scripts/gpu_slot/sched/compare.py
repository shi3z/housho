#!/usr/bin/env python3
"""Runs of scripts/gpu_slot/sched/run_replay.sh side by side, and the identity of what the sessions generated.
usage: compare.py <default.json> <other.json> [...]     (results of the SAME agent count; the first is the reference)

Identity: for every session, the hash after each finished turn must equal the reference's for the turns both runs
finished (tests/trace_replay.cpp: the hash is over the generated tokens in order). A difference means the engine's
arithmetic for a row depended on the other rows of a pass (or a scheduling bug): scheduling may only change timing."""
import json, sys
runs = [json.load(open(p)) for p in sys.argv[1:]]
ref = runs[0]
print("| run | turns | gen tok/s | prompt tok/s | prompt rows / gen | decode rows | ms/step | TTFT p50 / p95 / max s | TPOT p50 / p95 ms | ITL max ms | completion p50 / max s | sat out / forced | longest gap s | min MHz | throttled | identical turns |")
print("|---|---:|---:|---:|---:|---:|---:|---|---|---:|---|---|---:|---:|---:|---|")
bad = 0
for r in runs:
    st, g = r["stats"], r["gpu"]
    same = diff = 0
    for a, b in zip(ref["per_session"], r["per_session"]):
        for x, y in zip(a["turn_hashes"], b["turn_hashes"]):
            same += x == y
            diff += x != y
    bad += diff
    print("| %s | %d | %.1f | %.1f | %.2f | %.1f | %.1f | %.2f / %.1f / %.1f | %.0f / %.0f | %.0f | %.0f / %.0f | %s / %s | %.2f | %s | %.2f | %s |" % (
        r["label"], r["turns"], r["generated_tok_s"], r["prompt_tok_s"], r["prompt_evaluated_tokens"] / max(1, r["generated_tokens"]), r["mean_decode_rows"], r["ms_per_step"],
        r["ttft_s"]["p50"], r["ttft_s"]["p95"], r["ttft_s"]["max"], r["tpot_ms"]["p50"], r["tpot_ms"]["p95"], r["itl_ms"]["max"], r["completion_s"]["p50"], r["completion_s"]["max"],
        st.get("rows_sat_out", "-"), st.get("rows_forced", "-"), st.get("service_gap_max_s", 0.0), g["min_sm_clock_mhz"], g["throttled_fraction"],
        "%d of %d%s" % (same, same + diff, "" if diff == 0 else " DIFFERENT: %d" % diff)))
print("identity: %s" % ("PASS (every common turn generated the same tokens)" if bad == 0 else "FAIL (%d turns differ)" % bad))
sys.exit(1 if bad else 0)
