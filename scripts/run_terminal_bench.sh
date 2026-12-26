#!/bin/bash
# Terminal-Bench 4.1.0 through Harbor with the HOUSHO agent. Starts housho-serve unless one is listening.
#   scripts/run_terminal_bench.sh <model.gguf | default> <subset: smoke|preliminary|cpu|all> <mode> [concurrent tasks] [attempts]
# Model "default" (or "-"): $HOUSHO_MODEL, else Muse Glimmer 1.5 30B in ~/models/muse/gguf (the default model since
# 2026-12-25). The earlier Qwen hybrid is selected by naming its file. What follows from the file's architecture:
#   muse-glimmer   label housho/muse-glimmer-1.5-30b-int4-q4_k, 65,536 positions per sequence (CTX)
#   anything else  label housho/qwen3.8-flash-next-ud-iq4_xs, 32,768 positions per sequence, as before
# Official task definitions, time limits, resources and verifiers are used unchanged. Results: one Harbor job
# directory under results/official_benchmarks/terminal_bench/<job>, the server's data next to it.
# HARBOR_MODEL: the model label Harbor records (default: by architecture, above). CTX: positions per sequence.
# TTS='{"arm":"B","k":4,"wall_s":3600}': test-time scaling arm of the adapter (docs/test-time-scaling.md); unset: off.
# Subset `list:a,b,c`: exactly these tasks of the 4.1.0 directory. JOB with ':' in the default name is avoided by setting JOB.
set -u
MODEL=$1; SUBSET=$2; MODE=$3; N=${4:-4}; K=${5:-1}
case $MODEL in default|-) MODEL=${HOUSHO_MODEL:-$HOME/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf} ;; esac
[ -r "$MODEL" ] || echo "warning: model file not readable: $MODEL (only a server that is already listening can serve this job)"
# general.architecture is the first key of a GGUF file
ARCH=$(head -c 65536 "$MODEL" 2>/dev/null | grep -a -o -m1 -E 'qwen4exp|muse-glimmer' | head -n1)
if [ "$ARCH" = muse-glimmer ]; then DEF_LABEL=housho/muse-glimmer-1.5-30b-int4-q4_k; DEF_CTX=65536
else DEF_LABEL=housho/qwen3.8-flash-next-ud-iq4_xs; DEF_CTX=32768; fi
CTX=${CTX:-$DEF_CTX}
TB=${TB:-$HOME/git/housho-ext/terminal-bench-4.1.0}
BIN=${BIN:-build-native}
PORT=${PORT:-8088}
OUT=${OUT:-results/official_benchmarks/terminal_bench}
TASKS=${TASKS_DIR:-$TB/tasks}                   # TASKS_DIR: another task directory for list:a,b,c (development tasks outside Terminal-Bench 4.1)
EXPERIENCE=${EXPERIENCE:-results/official_benchmarks/experience/store}     # experience store (used by modes E, EW, F*)
case $SUBSET in ladder|ladder:*|pilot|pilot:*)                 # development pool on Terminal-Bench 2.0 tasks that are never used for experience
    TASKS=${TB2:-$HOME/git/housho-ext/tb2/terminal-bench}; OUT=${OUT_LADDER:-results/official_benchmarks/dev_ladder} ;;
esac
case $SUBSET in train:*)                         # experience training: tasks of Terminal-Bench 2.0, never evaluation tasks
    TASKS=${TB2:-$HOME/git/housho-ext/tb2/terminal-bench}; OUT=results/official_benchmarks/experience_training ;;
esac
JOB=${JOB:-tb41_${SUBSET}_${MODE}_n${N}_k${K}_$(date +%Y%m%d_%H%M%S)}
mkdir -p "$OUT/$JOB"
STARTED=0
if ! curl -sf "http://127.0.0.1:$PORT/v1/stats" > /dev/null; then
    SEQS=${SEQS:-48}
    "$BIN/housho-serve" --model "$MODEL" --seqs "$SEQS" --ctx-per-seq $CTX --port "$PORT" --data "$OUT/$JOB/serve" --experience "$EXPERIENCE" --snapshots ${SNAPSHOTS:-4} ${SERVE_ARGS:-} > "$OUT/$JOB/serve.log" 2>&1 &
    STARTED=$!
    until curl -sf "http://127.0.0.1:$PORT/v1/stats" > /dev/null; do
        kill -0 $STARTED 2>/dev/null || { echo "housho-serve did not start"; tail -5 "$OUT/$JOB/serve.log"; exit 1; }
        sleep 5
    done
fi
curl -s "http://127.0.0.1:$PORT/v1/stats" > "$OUT/$JOB/stats_before.json"
# which binary served this job: results of different binaries are not to be pooled without saying so
{ echo "bin $BIN"; echo "sha256 $(sha256sum "$BIN/housho-serve" | cut -d' ' -f1)"; echo "built $(date -Is -r "$BIN/housho-serve")"; echo "source $(git rev-parse HEAD)$(git diff --quiet || echo +local)"; echo "started_here $([ "$STARTED" != 0 ] && echo yes || echo "no (a server was already running: the binary above may not be the one serving)")"; } > "$OUT/$JOB/binary.txt"
INCLUDE=()
case $SUBSET in
    smoke|preliminary|dev)
        for t in $(python3 -c "import json,sys; print(' '.join(json.load(open('benchmarks/terminal_bench/subsets.json'))['$SUBSET']))"); do INCLUDE+=(-i "$t"); done ;;
    cpu) for t in $(python3 -c "import json; d=json.load(open('benchmarks/terminal_bench/subsets.json')); print(' '.join(r['task'] for r in d['tasks'] if not r['gpus']))"); do INCLUDE+=(-i "$t"); done ;;
    train:*)                                    # train:N = the first N tasks of the list, train:A-B = tasks A+1 .. B
        for t in $(python3 -c "import json; r='${SUBSET#train:}'; a,b=(r.split('-')+[None])[:2] if '-' in r else ('0',r); print(' '.join(json.load(open('benchmarks/experience/training_set.json'))['tasks'][int(a):int(b)]))"); do INCLUDE+=(-i "$t"); done ;;
    ladder|ladder:*|pilot|pilot:*)              # pilot / ladder = the whole part, <part>:A-B = tasks A+1 .. B of it
        for t in $(python3 -c "import json; d=json.load(open('benchmarks/experience/training_set.json')); part='${SUBSET%%:*}'; a,b=d['split'][part]; p=d['tasks'][a:b]; r='${SUBSET#*:}' if ':' in '${SUBSET}' else ''; x,y=(r.split('-') if r else ('0',str(len(p)))); print(' '.join(p[int(x):int(y)]))"); do INCLUDE+=(-i "$t"); done ;;
    all) ;;
    list:*) for t in $(echo "${SUBSET#list:}" | tr ',' ' '); do INCLUDE+=(-i "$t"); done ;;     # list:a,b,c = exactly these tasks
    *) INCLUDE+=(-i "$SUBSET") ;;                # a single task name
esac
echo "harbor run: $SUBSET, mode $MODE, $N concurrent tasks, $K attempts -> $OUT/$JOB (housho $(git rev-parse --short HEAD)$(git diff --quiet || echo +local), $(date -Is))" | tee "$OUT/$JOB/command.txt"
# HOUSHO_NET_POOL=<private range, e.g. 10.213.0.0/16>: every trial network gets a /27 of it instead of a subnet of
# the daemon's default pools (31 networks in all). Unset: Harbor's stock Docker environment. docs/docker-network-scaling.md
HARBOR_ENV=docker; [ -n "${HOUSHO_NET_POOL:-}" ] && HARBOR_ENV=housho_netpool:PooledDockerEnvironment
PYTHONPATH=benchmarks/harness harbor run -p "$TASKS" "${INCLUDE[@]}" -a housho_harbor:HoushoAgent -m ${HARBOR_MODEL:-$DEF_LABEL} \
    --ak server=http://127.0.0.1:$PORT --ak mode=$MODE --ak max_turns=500 ${OPTIONS:+--ak "options=$OPTIONS"} ${TTS:+--ak "tts=$TTS"} -n "$N" -k "$K" -e "$HARBOR_ENV" -y -o "$OUT" --job-name "$JOB/harbor" \
    > "$OUT/$JOB/harbor.log" 2>&1
echo "harbor exit $?" | tee -a "$OUT/$JOB/command.txt"
echo "model $MODEL (architecture ${ARCH:-unknown}); server args: seqs ${SEQS:-48} ctx-per-seq $CTX HOUSHO_NATIVE_BATCH=${HOUSHO_NATIVE_BATCH:-256} snapshots ${SNAPSHOTS:-4} ${SERVE_ARGS:-}; session options: ${OPTIONS:-none}; tts: ${TTS:-off}; env HOUSHO_PREFIX_WAIT=${HOUSHO_PREFIX_WAIT:-unset} HOUSHO_GDN_CHUNK=${HOUSHO_GDN_CHUNK:-unset} HOUSHO_ATTN_KERNEL=${HOUSHO_ATTN_KERNEL:-default} HOUSHO_MOE_GROUP=${HOUSHO_MOE_GROUP:-default} HOUSHO_NATIVE_KV_GIB=${HOUSHO_NATIVE_KV_GIB:-8} HOUSHO_KV_HOST_GIB=${HOUSHO_KV_HOST_GIB:-0}" >> "$OUT/$JOB/command.txt"
curl -s "http://127.0.0.1:$PORT/v1/stats" > "$OUT/$JOB/stats_after.json"
case $SUBSET in train:*) python3 scripts/experience_outcomes.py "$OUT/$JOB/harbor" "http://127.0.0.1:$PORT" > "$OUT/$JOB/experience_outcomes.txt" 2>&1 ;; esac
[ "$STARTED" != 0 ] && kill $STARTED
[ -f "$OUT/$JOB/serve/telemetry.csv" ] && python3 scripts/telemetry_summary.py "$OUT/$JOB/serve/telemetry.csv" "$OUT/$JOB/telemetry_summary.json" > /dev/null
exit 0
