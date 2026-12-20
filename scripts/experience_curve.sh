#!/bin/bash
# Learning curve of the experience memory.
#   scripts/experience_curve.sh <model.gguf> [concurrent tasks]
# Training tasks (Terminal-Bench 2.0, benchmarks/experience/training_set.json) are attempted in stages; after
# 0, 5, 10, 20, 40 and all of them the store is copied, strategies are distilled on the copy and the copy is
# frozen. Each frozen copy is then used, read-only, on the development tasks of Terminal-Bench 4.1 (mode E).
# Evaluation never writes to a store, and no evaluation outcome is ever posted to one.
# Needs the GPU to itself: every step starts and stops its own server.
set -eu
MODEL=$1; N=${2:-8}
ROOT=results/official_benchmarks/experience
LIVE=$ROOT/store_live
PORT=${PORT:-8088}
TOTAL=$(python3 -c "import json; print(json.load(open('benchmarks/experience/training_set.json'))['split']['train'][1])")   # the training part only; tasks beyond it are the development pool
mkdir -p "$LIVE"
snapshot() {                                     # $1 = number of training tasks behind it
    local S=$ROOT/store_$1
    [ -e "$S/FROZEN" ] && return 0
    rm -rf "$S.tmp"; mkdir -p "$S.tmp"; cp -a "$LIVE/." "$S.tmp/" 2>/dev/null || true; rm -f "$S.tmp/FROZEN"
    build-native/housho-serve --model "$MODEL" --seqs 8 --ctx-per-seq 32768 --port "$PORT" --data "$S.tmp/serve" --experience "$S.tmp" > "$S.tmp/serve.log" 2>&1 &
    local P=$!
    until curl -s "http://127.0.0.1:$PORT/v1/stats" > /dev/null; do kill -0 $P; sleep 5; done
    curl -s -X POST "http://127.0.0.1:$PORT/v1/experience/consolidate" -d '{"group":5}' > "$S.tmp/consolidate.json"
    curl -s -X POST "http://127.0.0.1:$PORT/v1/experience/freeze" > "$S.tmp/freeze.json"
    kill $P; wait $P 2>/dev/null || true
    mv "$S.tmp" "$S"
}
PREV=0
snapshot 0
for STAGE in 5 10 20 40 $TOTAL; do
    [ -e "$ROOT/store_$STAGE/FROZEN" ] && { PREV=$STAGE; continue; }
    EXPERIENCE=$LIVE JOB=train_${PREV}_${STAGE} scripts/run_terminal_bench.sh "$MODEL" train:$PREV-$STAGE EW "$N" 1
    snapshot $STAGE
    PREV=$STAGE
done
for STAGE in 0 5 10 20 40 $TOTAL; do
    [ -e "results/official_benchmarks/terminal_bench/tb41_dev_E_store${STAGE}/summary.json" ] && continue
    EXPERIENCE=$ROOT/store_$STAGE JOB=tb41_dev_E_store${STAGE} scripts/run_terminal_bench.sh "$MODEL" dev E "$N" 1
    python3 scripts/summarize_harbor_job.py results/official_benchmarks/terminal_bench/tb41_dev_E_store${STAGE} > /dev/null
done
python3 scripts/experience_curve_report.py "$ROOT" results/official_benchmarks/terminal_bench > "$ROOT/learning_curve.json"
