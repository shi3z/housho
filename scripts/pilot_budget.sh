#!/bin/bash
# Pilot for choosing a development budget: the baseline on the 8 pilot tasks (benchmarks/experience/training_set.json,
# part "pilot"), each with its own official time limit and no token budget. From the time and tokens at which the
# solved tasks ended, scripts/pilot_budget_report.py lists the share solved within smaller budgets.
# Pilot results are tuning data: they are never reported as an evaluation, and the pilot tasks are not evaluated again.
#   scripts/pilot_budget.sh <model.gguf> [job name]
set -eu
MODEL=$1; JOB=${2:-pilot_D_$(date +%Y%m%d_%H%M)}
export HOUSHO_MOE_GROUP=16 HOUSHO_NATIVE_BATCH=1024 HOUSHO_NATIVE_KV_GIB=12
LADDER_OUT=${LADDER_OUT:-results/official_benchmarks/dev_ladder}      # runs of another server binary go to a directory of their own
JOB=$JOB SERVE_ARGS="--prefill-chunk 1024" SEQS=24 CTX=65536 OUT_LADDER=$LADDER_OUT scripts/run_terminal_bench.sh "$MODEL" pilot D 8 1
D=$LADDER_OUT/$JOB
python3 scripts/summarize_harbor_job.py "$D" > "$D/summary.txt" 2>&1 || true
python3 -I scripts/failure_analysis.py "$D" > /dev/null || true
python3 scripts/pilot_budget_report.py "$D" > "$D/budget_curve.md"
python3 -I scripts/post_solution_analysis.py "$D" > /dev/null || true
echo "PILOT_DONE $D"
