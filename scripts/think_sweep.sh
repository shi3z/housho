#!/bin/bash
# Thinking budget per turn, on a small fixed task set (default: the 8 pilot tasks, tuning only).
#   scripts/think_sweep.sh <model.gguf> "<conditions>" [task set]
# Conditions: T256 T512 T1024 T3000 T8192 (fixed budget; at the budget the runtime closes the deliberation in the
# context and the turn goes on, nothing is discarded), RA (adaptive: extended while it adds something new),
# AG256 AG512 AG1024 (action-guided: that budget on ordinary turns, 4,096 for the first turn and when stuck).
# BASE_OPTIONS (JSON) is merged into every condition, e.g. '{"time_budget_s":1200,"token_budget":30000}'.
set -eu
MODEL=$1; CONDS=$2; SET=${3:-pilot}; OUT=${SWEEP_OUT:-results/official_benchmarks/dev_ladder}
export HOUSHO_MOE_GROUP=16 HOUSHO_NATIVE_BATCH=1024 HOUSHO_NATIVE_KV_GIB=12
for C in $CONDS; do
    MODE=D
    case $C in
        # harness modes: named before the T* pattern (TM used to fall into it and stop the sweep with invalid JSON)
        AIR|AIRI|AIR512|TM|DYNT|DYNR|DYNP|AIRP|AIRPI) O='{}'; MODE=$C ;;                  # adaptive intelligence runtime and its no-inheritance control (harness modes)
        T8192) O='{"think_budget":8192,"max_tokens":12000}' ;;
        T16384) O='{"think_budget":16384,"max_tokens":20000}' ;;
        DYN) O='{}'; MODE=DYN ;;                       # dynamic tiered budget (harness mode)
        T*) O="{\"think_budget\":${C#T}}" ;;
        RA) O='{"think_budget":2000,"think_adaptive":true,"think_budget_max":16000,"answer_budget_max":12000}' ;;
        AG*) O="{\"think_budget\":${C#AG},\"think_action\":true,\"think_action_long\":4096}" ;;
        *) echo "unknown condition $C"; exit 2 ;;
    esac
    O=$(python3 -c "import json,sys; o=json.loads(sys.argv[1]); o.update(json.loads(sys.argv[2])); print(json.dumps(o))" "$O" "${BASE_OPTIONS:-{\}}")
    JOB=${SET//:/_}_think_$C${TAG:-}
    [ -e "$OUT/$JOB/summary.json" ] && continue
    # stopping rules fixed in advance (docs/think-budget-protocol.md); decisions are logged
    python3 scripts/think_sweep_gate.py "$OUT" "${SET//:/_}" "$C" >> "$OUT/sweep_decisions_${SET//:/_}.txt" || continue
    JOB=$JOB OPTIONS=$O SERVE_ARGS="--prefill-chunk 1024" SEQS=24 CTX=${SWEEP_CTX:-65536} OUT_LADDER=$OUT scripts/run_terminal_bench.sh "$MODEL" "$SET" $MODE ${CONCURRENT:-8} 1
    python3 scripts/summarize_harbor_job.py "$OUT/$JOB" > "$OUT/$JOB/summary.txt" 2>&1 || true
    python3 -I scripts/failure_analysis.py "$OUT/$JOB" > /dev/null || true
    case $C in *P|*P[IX]) python3 scripts/probe_report.py "$OUT/$JOB" > /dev/null || true ;; esac
    echo "$C done: $OUT/$JOB ($(date -Is))"
done
echo THINK_SWEEP_DONE
