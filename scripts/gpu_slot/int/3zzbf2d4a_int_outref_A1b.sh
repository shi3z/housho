#!/bin/bash
# muse-int: tool output by reference, run A1b = RE-RUN of A1 under the same registered conditions (docs/tool-dedup-study.md section 7).
# A1 (2026-12-26 21:17) is kept as a recorded failed run: all 8 agents had ended after 30 min, then the harness sat 24 min in one
# task's verifier / teardown phase until the 3,240 s limit, so the job-level server counters were never written. The limit is NOT lengthened.
# REAL AGENTS, development measurement, not an official score. Hard timeout 3240 s (stated: longer than 20 minutes).
S=/tmp/claude-1000/s/361883821474/scratchpad
export OUTREF_BUDGET=$(cat $S/int/chosen_budget 2>/dev/null || echo 48000)
exec /home/shi3z/git/housho-muse-int/scripts/gpu_slot/dedup/outref_run.sh muse_outref_A1b ''
