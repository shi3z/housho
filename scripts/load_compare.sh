#!/bin/bash
# Kernel switches under real agent load: the same server binary with the switches off and on, the same tasks, the
# same thinking budget, at 1, 8, 16 and 32 concurrent sessions. Protocol: docs/agent-load-switches-protocol.md.
#   scripts/load_compare.sh <model.gguf> <dir with housho-serve of the branch speed> [out dir]
# Tasks: the 8 pilot tasks (tuning tasks; nothing here is a score). 8 sessions: each task once; 16 and 32: each
# task 2 and 4 times; 1 session: the first two tasks, one after the other. Mode D, T512, 20,000 generated tokens.
# A level that exists (summary.json) is skipped; a level is not started above 70 °C.
set -u
MODEL=$1; BINDIR=$(cd "$2" && pwd); OUT=${3:-results/official_benchmarks/dev_load_switches}
SW="HOUSHO_Q8_NB=auto HOUSHO_GDN_DIRECT=4 HOUSHO_ROUTER_NT=auto HOUSHO_MOE_GROUP_SCAN=1"
OPT='{"think_budget":512,"token_budget":20000}'
export HOUSHO_MOE_GROUP=16 HOUSHO_NATIVE_BATCH=1024 HOUSHO_NATIVE_KV_GIB=12
mkdir -p "$OUT"
one() {     # config, env string, level name, task set, concurrent, attempts
    local cfg=$1 envs=$2 lvl=$3 set=$4 n=$5 k=$6
    local job=load_${cfg}_$lvl
    [ -e "$OUT/$job/summary.json" ] && return
    while pgrep -x housho-serve > /dev/null; do sleep 5; done
    local w=0; while [ "$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader)" -gt 70 ] && [ $w -lt 120 ]; do sleep 5; w=$((w+1)); done
    env $envs BIN="$BINDIR" JOB=$job OPTIONS="$OPT" SERVE_ARGS="--prefill-chunk 1024" SEQS=48 CTX=65536 OUT_LADDER=$OUT scripts/run_terminal_bench.sh "$MODEL" "$set" D $n $k
    python3 scripts/summarize_harbor_job.py "$OUT/$job" > "$OUT/$job/summary.txt" 2>&1 || true
    echo "$job done ($(date -Is))"
}
for lvl in "p8 pilot 8 1" "p16 pilot 16 2" "p32 pilot 32 4" "p1 pilot:0-2 1 1"; do
    set -- $lvl
    one default X=0 $1 $2 $3 $4
    one switches "$SW" $1 $2 $3 $4
done
echo LOAD_COMPARE_DONE
