#!/bin/bash
# muse-int: tool output by reference, run A2 of the registered A/B (docs/tool-dedup-study.md section 7; order A1 B1 B2 A2).
# REAL AGENTS, development measurement, not an official score. Budget: the one chosen by the budget sweep, read from
# $S/int/chosen_budget (48,000 when the file does not exist). Hard timeout 3240 s (stated: longer than 20 minutes).
S=/tmp/claude-1000/s/361883821474/scratchpad
export OUTREF_BUDGET=$(cat $S/int/chosen_budget 2>/dev/null || echo 48000)
exec /home/shi3z/git/housho-muse-int/scripts/gpu_slot/dedup/13_outref_A2.sh
