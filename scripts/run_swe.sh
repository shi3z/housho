#!/usr/bin/env bash
# Software-engineering benchmark, one condition at a time on the whole GPU, so that completion times can be compared.
# Every condition gets the same budgets per stage (generated tokens, wall-clock seconds, tool calls), shared by all
# of its agents, and starts from a card cooled to $COOL degrees.
#
#   scripts/run_swe.sh <model.gguf> <out dir> <label> [label ...]
#
# labels:  A  long context, one agent        C  bounded context with memory, one agent (the single-agent baseline)
#          B  bounded context, no memory     D  C plus address prediction
#          E  lead with adaptive workers     E2 E4 E8 E16  lead with a fixed number of worker places
set -u
MODEL=${1:?model}; OUT=${2:?out dir}; shift 2
BIN=${BIN:-build-hb}
EXE=${EXE:-bench_swe}            # bench_swe_native with BIN=build-native runs the same benchmark on the native engine
COOL=${COOL:-65}
STAGES=${STAGES:-6}
TOK=${STAGE_TOKENS:-40000}; SEC=${STAGE_SECONDS:-1200}; TOOLS=${STAGE_TOOLS:-200}
export HOUSHO_MMQ_ID_J=${HOUSHO_MMQ_ID_J:-8}
mkdir -p "$OUT"
for L in "$@"; do
    while [ "$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader)" -gt "$COOL" ]; do sleep 5; done
    case $L in
        A)   ARGS="--conditions A --seqs 3 --ctx-per-seq 131072" ;;
        B|C|D) ARGS="--conditions $L --seqs 4 --ctx-per-seq 24576" ;;
        E)   ARGS="--conditions E --workers 0 --seqs 24 --ctx-per-seq 20480" ;;
        E*)  ARGS="--conditions E --workers ${L#E} --seqs 24 --ctx-per-seq 20480" ;;
        *)   echo "unknown label $L"; exit 2 ;;
    esac
    echo "== $L ($ARGS)"
    $BIN/$EXE --model "$MODEL" --swe benchmarks/swe --out "$OUT" --label "$L" $ARGS --stages "$STAGES" --budget 10000 \
        --stage-tokens "$TOK" --stage-seconds "$SEC" --stage-tools "$TOOLS" >> "$OUT/stdout.log" 2> "$OUT/stderr_$L.log"
    echo "   exit $?"
done
