#!/bin/bash
# Experience memory, four ways, same model and same budget per task:
#   X0 no experience memory
#   X1 raw records of earlier attempts (successes and failures), shown once by the runtime           (control)
#   X2 strategies distilled from those records, shown once by the runtime                             (control)
#   X3 the agent searches and opens records and strategies itself (exp_search / exp_read)
# usage: scripts/engramer_compare.sh <model.gguf> <training tasks, e.g. 8> <evaluation subset, e.g. ladder:0-16> [concurrent]
# Session options common to all conditions come from BASE_OPTIONS (JSON), e.g. the time and token budget.
# Training tasks are train:0-N of benchmarks/experience/training_set.json; evaluation tasks come from a part of that
# file that is never written to a store. Stores are frozen before any evaluation; evaluation never posts outcomes.
set -eu
MODEL=$1; T=$2; EVAL=$3; N=${4:-8}
ROOT=${ROOT:-results/official_benchmarks/engramer}; LIVE=$ROOT/store_live; PORT=${PORT:-8088}; BIN=${BIN:-build-native}
BASE=${BASE_OPTIONS:-{\}}
mkdir -p "$LIVE"
merge() { python3 -c "import json,sys; o=json.loads(sys.argv[1]); o.update(json.loads(sys.argv[2])); print(json.dumps(o))" "$BASE" "$1"; }
if [ ! -e "$ROOT/train_0_$T/summary.json" ]; then
    EXPERIENCE=$LIVE JOB=train_0_$T OPTIONS=$BASE scripts/run_terminal_bench.sh "$MODEL" "train:0-$T" EW "$N" 1
    cp -a results/official_benchmarks/experience_training/train_0_$T "$ROOT/" 2>/dev/null || true
    python3 scripts/summarize_harbor_job.py "$ROOT/train_0_$T" > /dev/null || true
fi
freeze() {                                       # $1 = store name, $2 = 1 to distil strategies first
    local S=$ROOT/$1
    [ -e "$S/FROZEN" ] && return 0
    mkdir -p "$S.tmp"; cp -a "$LIVE/." "$S.tmp/"
    "$BIN/housho-serve" --model "$MODEL" --seqs 8 --ctx-per-seq 32768 --port "$PORT" --data "$S.tmp/serve" --experience "$S.tmp" > "$S.tmp/serve.log" 2>&1 &
    local P=$!
    until curl -s "http://127.0.0.1:$PORT/v1/stats" > /dev/null; do kill -0 $P; sleep 5; done
    [ "$2" = 1 ] && curl -s -X POST "http://127.0.0.1:$PORT/v1/experience/consolidate" -d '{"group":4}' > "$S.tmp/consolidate.json"
    curl -s -X POST "http://127.0.0.1:$PORT/v1/experience/freeze" > "$S.tmp/freeze.json"
    kill $P; wait $P 2>/dev/null || true
    mv "$S.tmp" "$S"
}
freeze store_raw_$T 0
freeze store_strategy_$T 1
run() {                                          # $1 = condition, $2 = mode, $3 = store ('' for none), $4 = options
    [ -e "$ROOT/$1/summary.json" ] && return 0
    EXPERIENCE=${3:+$ROOT/$3} OUT_LADDER=$ROOT JOB=$1 OPTIONS=$(merge "$4") scripts/run_terminal_bench.sh "$MODEL" "$EVAL" "$2" "$N" 1
    python3 scripts/summarize_harbor_job.py "$ROOT/$1" > /dev/null || true
    python3 -I scripts/failure_analysis.py "$ROOT/$1" > /dev/null || true
    echo "$1 done ($(date -Is))"
}
run X0_none D "" '{}'
run X3_agent_search E store_strategy_$T '{"experience_kinds":"all","experience_view":"tools"}'
run X2_strategies_shown E store_strategy_$T '{"experience_kinds":"strategy","experience_view":"shown"}'
run X1_raw_shown E store_raw_$T '{"experience_kinds":"episode","experience_view":"shown"}'
python3 scripts/engramer_report.py "$ROOT" X0_none X1_raw_shown X2_strategies_shown X3_agent_search > "$ROOT/report.md"
echo ENGRAMER_COMPARE_DONE
