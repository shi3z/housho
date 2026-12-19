#!/usr/bin/env bash
# Independent projects at once on one model instance: 1, 2, 4, 8 and 16 of them, then the task-order comparison.
# Every run starts from a card cooled to $COOL degrees.
#
#   scripts/run_projects.sh <model.gguf> <out dir>
set -u
MODEL=${1:?model}; OUT=${2:?out dir}
BIN=${BIN:-build-hb}
COOL=${COOL:-65}
KINDS=benchmarks/projects/kvstore,benchmarks/projects/textstat,benchmarks/projects/ledger,benchmarks/swe
export HOUSHO_MMQ_ID_J=${HOUSHO_MMQ_ID_J:-8}
mkdir -p "$OUT"
cool() { while [ "$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader)" -gt "$COOL" ]; do sleep 5; done; }
for n in ${COUNTS:-1 2 4 8 16}; do
    cool
    echo "== $n projects, one agent each"
    $BIN/bench_projects --model "$MODEL" --projects $KINDS --count "$n" --out "$OUT" --label "single_$n" --mode single \
        --seqs $((n + 4)) --ctx-per-seq 20480 --stage-tokens 40000 --stage-seconds 1800 --stage-tools 200 >> "$OUT/stdout.log" 2> "$OUT/stderr_single_$n.log"
    echo "   exit $?"
done
for n in ${LEAD_COUNTS:-1 4 8}; do
    cool
    echo "== $n projects, a lead with adaptive workers each"
    $BIN/bench_projects --model "$MODEL" --projects $KINDS --count "$n" --out "$OUT" --label "lead_$n" --mode lead \
        --seqs $((n * 3 + 6 > 30 ? 30 : n * 3 + 6)) --ctx-per-seq $((n > 4 ? 16384 : 20480)) --max-tokens $((n > 4 ? 5000 : 6000)) \
        --stage-tokens 40000 --stage-seconds 1800 --stage-tools 200 >> "$OUT/stdout.log" 2> "$OUT/stderr_lead_$n.log"
    echo "   exit $?"
done
for cfg in "cp natural" "fifo natural" "cp reversed" "fifo reversed"; do
    set -- $cfg
    cool
    echo "== task graph: $1, $2 order, 2 workers"
    $BIN/bench_dag --model "$MODEL" --project benchmarks/projects/ledger --out "$OUT/dag" --policy "$1" --order "$2" --workers 2 >> "$OUT/stdout_dag.log" 2> "$OUT/stderr_dag_$1_$2.log"
    echo "   exit $?"
done
