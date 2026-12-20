#!/bin/bash
# Development comparison of the runtime optimizations on the eight fixed development tasks (subset "dev").
# One condition after the other, each with its own server, eight tasks at once, one attempt.
#   scripts/dev_opt_chain.sh <model.gguf> "<conditions>"        e.g. "OPT-0 OPT-P OPT-S OPT-ALL"
# These are development runs on tasks used for tuning: never reported as official results.
#   OPT-0    as the interrupted baseline: mode D, first attention kernels (HOUSHO_ATTN_KERNEL=v1), expert groups of 8
#   OPT-A    tiled attention kernels and indexer pooling (results bitwise as OPT-0's kernels), otherwise OPT-0
#   OPT-M    OPT-A + expert groups of 16 (bitwise the same results)
#   OPT-P    OPT-A + fewer prompt tokens: deliberation dropped from the history, low-water compaction, stable prefix (mode DP)
#   OPT-P1/P2/P3  OPT-A + one of the three parts of OPT-P alone (modes DP1, DP2, DP3)
#   OPT-L28 / OPT-L32 / OPT-L64   OPT-A + a context budget of 28,000 / 32,000 / 60,000 tokens (compaction rare or absent)
#   OPT-S    OPT-A + scheduler settings given in SCHED_ARGS
#   OPT-G    OPT-A + chunked delta rule in prompt evaluation (HOUSHO_GDN_CHUNK=16)
#   V2-CUR / V2-LONG28 / V2-LONG60 / V2-LEAN / V2-LEAN-NOSTRIP   second round on one engine configuration (see below)
#   OPT-ALL  OPT-M + the mode in ALL_MODE (default DP) + SCHED_ARGS
set -u
MODEL=$1; CONDS=$2
export OUT=${CHAIN_OUT:-results/official_benchmarks/dev_opt}
for C in $CONDS; do
    while [ "$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader)" -gt "${COOL:-62}" ]; do sleep 10; done
    unset HOUSHO_GDN_CHUNK HOUSHO_ATTN_KERNEL HOUSHO_MOE_GROUP HOUSHO_NATIVE_BATCH HOUSHO_NATIVE_KV_GIB HOUSHO_KV_HOST_GIB; SERVE_ARGS=""; MODE=D; OPTIONS=""; CTXS=32768
    case $C in
        OPT-0) export HOUSHO_ATTN_KERNEL=v1 ;;
        OPT-A) ;;
        OPT-M) export HOUSHO_MOE_GROUP=16 ;;
        OPT-P) MODE=DP ;;
        OPT-P1) MODE=DP1 ;;
        OPT-P2) MODE=DP2 ;;
        OPT-P3) MODE=DP3 ;;
        OPT-L|OPT-L28) OPTIONS='{"context_budget":28000,"context_budget_max":28000}' ;;
        OPT-L32) OPTIONS='{"context_budget":32000,"context_budget_max":32000}'; CTXS=40960 ;;
        OPT-L64) OPTIONS='{"context_budget":60000,"context_budget_max":60000}'; CTXS=65536 ;;
        OPT-G) export HOUSHO_GDN_CHUNK=16 ;;
        OPT-S) SERVE_ARGS="${SCHED_ARGS:-}" ;;
        OPT-ALL) export HOUSHO_MOE_GROUP=16; MODE=${ALL_MODE:-DP}; SERVE_ARGS="${SCHED_ARGS:-}"; OPTIONS="${ALL_OPTIONS:-}" ;;
        # Second round, one engine configuration for all (tiled attention, expert groups of 16, 1,024 tokens per step,
        # 12 GiB of positional pages); the conditions differ in how the context is kept.
        V2-CUR|V2-LONG28|V2-LONG60|V2-LEAN|V2-LEAN-NOSTRIP|V2-VCM|LAD-D|LAD-E|LAD-F|LAD-G|LAD-E2|LAD-E4|LAD-E8|LAD-E16|LAD-I2|LAD-I4|LAD-I8|LAD-I16)
            export HOUSHO_MOE_GROUP=16 HOUSHO_NATIVE_BATCH=1024 HOUSHO_NATIVE_KV_GIB=12; SERVE_ARGS="--prefill-chunk 1024"
            case $C in
                V2-LONG28) OPTIONS='{"context_budget":28000,"context_budget_max":28000}' ;;
                V2-LONG60) OPTIONS='{"context_budget":60000,"context_budget_max":60000}'; CTXS=65536; export HOUSHO_NATIVE_KV_GIB=14 ;;
                V2-LEAN) MODE=DP ;;
                # virtual context memory: contexts are kept (60,000 tokens), positional pages move to host memory under
                # pressure instead of contexts being rebuilt; if a context does reach its limit it is rebuilt to half
                # with a reusable prefix
                # Intelligence ladder on top of the virtual context memory configuration (LAD-C is V2-VCM):
                #   LAD-D + adaptive reasoning, LAD-E + adaptive thought fork (LAD-E<n>: n branches, LAD-I<n>: n independent
                #   branches without inherited state, the control), LAD-F + verifier-guided search, LAD-G + experience memory
                LAD-*) VCM='"context_budget":60000,"context_budget_max":60000,"compact_target":0.5,"stable_prefix":true,"strip_thinking":false'
                    RA='"think_budget":2000,"think_adaptive":true,"think_budget_max":16000,"answer_budget_max":12000'
                    CTXS=65536; export HOUSHO_KV_HOST_GIB=32
                    case $C in
                        LAD-D) MODE=RA; OPTIONS="{$VCM}" ;;
                        LAD-E) MODE=TFA; OPTIONS="{$VCM,$RA}" ;;
                        LAD-E*) MODE=TF${C#LAD-E}; OPTIONS="{$VCM,$RA}" ;;
                        LAD-I*) MODE=I${C#LAD-I}; OPTIONS="{$VCM,$RA}" ;;
                        LAD-F) MODE=VA; OPTIONS="{$VCM,$RA}" ;;
                        LAD-G) MODE=GA; OPTIONS="{$VCM}" ;;
                    esac ;;
                V2-VCM) OPTIONS='{"context_budget":60000,"context_budget_max":60000,"compact_target":0.5,"stable_prefix":true}'; CTXS=65536; export HOUSHO_KV_HOST_GIB=32 ;;
                V2-LEAN-NOSTRIP) OPTIONS='{"compact_target":0.5,"stable_prefix":true}' ;;
            esac ;;
        *) echo "unknown condition $C"; continue ;;
    esac
    # the same budget for every condition: wall time and generated tokens per task (official limits are far larger: 8 h)
    OPTIONS=$(python3 -c "import json,sys; o=json.loads(sys.argv[1] or '{}'); o.update(time_budget_s=float(sys.argv[2]), token_budget=int(sys.argv[3])); print(json.dumps(o))" "$OPTIONS" "${TIME_BUDGET_S:-2700}" "${TOKEN_BUDGET:-120000}")
    # TASKSET: dev (Terminal-Bench 4.1 development tasks, default) or a part of the Terminal-Bench 2.0 pool such as ladder:0-16
    JOB=${C}_dev8_$(date +%Y%m%d_%H%M) SERVE_ARGS="$SERVE_ARGS" OPTIONS="$OPTIONS" SEQS=${SEQS:-24} CTX=$CTXS OUT_LADDER=$OUT scripts/run_terminal_bench.sh "$MODEL" "${TASKSET:-dev}" $MODE ${CONCURRENT:-8} 1
    D=$(ls -d $OUT/${C}_dev8_* | tail -1)
    python3 scripts/summarize_harbor_job.py "$D" > "$D/summary.txt" 2>&1
    echo "$C done: $D ($(date -Is))"
done
