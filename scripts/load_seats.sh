#!/bin/bash
# Real agent load on 32 physical state seats with 32 / 64 / 128 / 256 logical agents.
# Protocol: docs/agent-load-seats-protocol.md (registered before any run).
#   scripts/load_seats.sh <model.gguf> <dir with housho-serve of branch vcm3-speed> [out dir] [levels="32 64 128 256"]
# Five light pilot tasks (1 CPU, 2 GB each), each attempted k times so that tasks >= logical agents; mode D, T512,
# 20,000 generated tokens per task. A level starts only if the previous one finished without a server error and the
# host stayed inside its limits (see the protocol); otherwise the script stops there.
set -u
cd "$(dirname "$0")/.."
MODEL=$1; BINDIR=$(cd "$2" && pwd); OUT=${3:-results/official_benchmarks/dev_load_seats}; LEVELS=${4:-"32 64 128 256"}
TASKS=$HOME/git/housho-ext/tb2/terminal-bench; PORT=8088
LIGHT="large-scale-text-editing mailman dna-assembly custom-memory-heap-crash fix-ocaml-gc"
SW="HOUSHO_Q8_NB=auto HOUSHO_GDN_DIRECT=4 HOUSHO_ROUTER_NT=auto HOUSHO_MOE_GROUP_SCAN=1 HOUSHO_IDX_BUCKET=64 HOUSHO_STREAM=1 ${EXTRA_ENV:-}"
OPT='{"think_budget":512,"token_budget":20000}'
export HOUSHO_MOE_GROUP=16 HOUSHO_NATIVE_BATCH=1024 HOUSHO_NATIVE_KV_GIB=${KV_GIB:-10} HOUSHO_KV_HOST_GIB=${KV_HOST_GIB:-24} HOUSHO_STATE_SEATS=32
mkdir -p "$OUT"; INC=(); for t in $LIGHT; do INC+=(-i "$t"); done
for N in $LEVELS; do
    JOB=seats32_a$N${TAG:-}; D=$OUT/$JOB
    [ -e "$D/summary.json" ] && continue
    K=$(( (N + 4) / 5 ))
    while pgrep -x housho-serve > /dev/null; do sleep 5; done
    w=0; while [ "$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader)" -gt 70 ] && [ $w -lt 120 ]; do sleep 5; w=$((w+1)); done
    mkdir -p "$D"
    env $SW "$BINDIR/housho-serve" --model "$MODEL" --seqs $((N + 16)) --ctx-per-seq 65536 --port $PORT --data "$D/serve" \
        --experience results/official_benchmarks/experience/store --snapshots 4 --prefill-chunk 1024 > "$D/serve.log" 2>&1 &
    S=$!
    until curl -s -m 5 "http://127.0.0.1:$PORT/v1/stats" > /dev/null; do kill -0 $S 2>/dev/null || { echo "server did not start"; tail -5 "$D/serve.log"; exit 1; }; sleep 5; done
    curl -s -m 20 "http://127.0.0.1:$PORT/v1/stats" > "$D/stats_before.json"
    { echo "bin $BINDIR"; echo "sha256 $(sha256sum "$BINDIR/housho-serve" | cut -d' ' -f1)"; echo "source $(git -C "$BINDIR/.." rev-parse HEAD)"; echo "env $SW seats 32 kv_gib $HOUSHO_NATIVE_KV_GIB kv_host_gib $HOUSHO_KV_HOST_GIB"; } > "$D/binary.txt"
    echo "harbor run: light pilot x$K, mode D, $N concurrent -> $D ($(date -Is))" | tee "$D/command.txt"
    # host load every 10 s: load average, free memory, free disk, running containers
    ( while kill -0 $S 2>/dev/null; do echo "$(date +%s),$(cut -d' ' -f1 /proc/loadavg),$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo),$(df --output=avail -BG / | tail -1 | tr -dc 0-9),$(docker ps -q | wc -l)"; sleep 10; done ) > "$D/host.csv" &
    # HOUSHO_NET_POOL=<private range, e.g. 10.213.0.0/16>: every trial network gets a /27 of it instead of a subnet of
    # the daemon's default pools (31 networks in all). Unset: Harbor's stock Docker environment. docs/docker-network-scaling.md
    HARBOR_ENV=docker; [ -n "${HOUSHO_NET_POOL:-}" ] && HARBOR_ENV=housho_netpool:PooledDockerEnvironment
    PYTHONPATH=benchmarks/harness harbor run -p "$TASKS" "${INC[@]}" -a housho_harbor:HoushoAgent -m housho/qwen3.8-flash-next-ud-iq4_xs \
        --ak server=http://127.0.0.1:$PORT --ak mode=D --ak max_turns=500 --ak "options=$OPT" -n "$N" -k "$K" -e "$HARBOR_ENV" -y -o "$OUT" --job-name "$JOB/harbor" > "$D/harbor.log" 2>&1
    echo "harbor exit $?" | tee -a "$D/command.txt"
    curl -s -m 60 "http://127.0.0.1:$PORT/v1/stats" > "$D/stats_after.json" || echo "stats did not answer within 60 s" | tee -a "$D/command.txt"
    kill $S; for i in $(seq 24); do kill -0 $S 2>/dev/null || break; sleep 5; done
    kill -0 $S 2>/dev/null && { echo "server did not end on SIGTERM; killed" | tee -a "$D/command.txt"; kill -9 $S; }
    [ -f "$D/serve/telemetry.csv" ] && python3 scripts/telemetry_summary.py "$D/serve/telemetry.csv" "$D/telemetry_summary.json" > /dev/null
    python3 scripts/summarize_harbor_job.py "$D" > "$D/summary.txt" 2>&1 || true
    echo "$JOB done ($(date -Is))"
    # stop rules
    [ -s "$D/stats_after.json" ] || { echo "STOP: no final statistics (server not answering)"; exit 4; }
    grep -qi "decode failed\|out of sequences\|no recurrent state buffer\|terminate called" "$D/serve.log" && { echo "STOP: server error in $JOB"; exit 4; }
    NF=$(grep -l "address pools have been fully subnetted" "$D"/harbor/*/result.json 2>/dev/null | wc -l)
    [ "$NF" -gt 0 ] && { echo "STOP: $NF trials had no Docker network (address pools of the daemon exhausted) in $JOB"; exit 6; }
    awk -F, '$3<8 || $4<40 {bad=1} END{exit bad?0:1}' "$D/host.csv" && { echo "STOP: host limit reached in $JOB (memory < 8 GB or disk < 40 GB)"; exit 5; }
done
echo LOAD_SEATS_DONE
