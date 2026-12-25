#!/bin/bash
# muse-int: scheduler study replay s54c_budget250_srpt of muse-sched (scripts/gpu_slot/sched/README.md), binary of muse-int with muse-sched merged. SYNTHETIC load, greedy. At most 18 minutes after the cool-down.
S=/tmp/claude-1000/s/361883821474/scratchpad; W=/home/shi3z/git/housho-muse-int
mkdir -p $S/int/sched
W=$W BIN=$S/int/bin/trace_replay.v6 OUT=$S/int/sched bash $W/scripts/gpu_slot/sched/run_replay.sh s54c_budget250_srpt
