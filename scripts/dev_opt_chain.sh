#!/bin/bash
# Development comparison of the runtime optimizations on the eight fixed development tasks (subset "dev").
# One condition after the other, each with its own server, eight tasks at once, one attempt.
#   scripts/dev_opt_chain.sh <model.gguf> "<conditions>"        e.g. "OPT-0 OPT-P OPT-S OPT-ALL"
# These are development runs on tasks used for tuning: never reported as official results.
#   OPT-0    as the interrupted baseline (mode D)
#   OPT-P    fewer prompt tokens: deliberation dropped from the history, low-water compaction, stable prefix (mode DP)
#   OPT-G    chunked delta rule in prompt evaluation (HOUSHO_GDN_CHUNK=16), otherwise OPT-0
#   OPT-S    decode-first scheduling (--target-step-ms, shortest prompt first), otherwise OPT-0
#   OPT-ALL  OPT-P + OPT-S (+ OPT-G only if ALL_GDN=1)
set -u
MODEL=$1; CONDS=$2
STEP_MS=${STEP_MS:-150}
export OUT=results/official_benchmarks/dev_opt
for C in $CONDS; do
    while [ "$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader)" -gt "${COOL:-62}" ]; do sleep 10; done
    unset HOUSHO_GDN_CHUNK; SERVE_ARGS=""; MODE=D
    case $C in
        OPT-0) ;;
        OPT-P) MODE=DP ;;
        OPT-G) export HOUSHO_GDN_CHUNK=16 ;;
        OPT-S) SERVE_ARGS="--target-step-ms $STEP_MS --prefill-policy 1" ;;
        OPT-ALL) MODE=DP; SERVE_ARGS="--target-step-ms $STEP_MS --prefill-policy 1"; [ "${ALL_GDN:-0}" = 1 ] && export HOUSHO_GDN_CHUNK=16 ;;
        *) echo "unknown condition $C"; continue ;;
    esac
    JOB=${C}_dev8_$(date +%Y%m%d_%H%M) SERVE_ARGS="$SERVE_ARGS" SEQS=${SEQS:-24} scripts/run_terminal_bench.sh "$MODEL" dev $MODE 8 1
    D=$(ls -d $OUT/${C}_dev8_* | tail -1)
    python3 scripts/summarize_harbor_job.py "$D" > "$D/summary.txt" 2>&1
    echo "$C done: $D ($(date -Is))"
done
