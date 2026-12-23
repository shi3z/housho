#!/bin/bash
# VCM3 stability: turns, tool waits, forks, cancellation, prefix snapshots and session restarts together, on state seats
# with positional pages leaving the GPU as well (tests/vcm3_soak.cpp).
#   scripts/vcm3_soak.sh <build dir> <model.gguf> <out dir>
# Each stage is a pair of runs of the same logical schedule (same seed):
#   ref_*    the reference: waves of $WAVE agents, no state seats, no host tier (nothing leaves the GPU; the test checks it)
#   seats_*  all agents at once, HOUSHO_STATE_SEATS=$SEATS, page pool HOUSHO_NATIVE_KV_GIB=$KV_GIB with
#            HOUSHO_KV_HOST_GIB=$KV_HOST_GIB of host memory (the settings of the kv_* cases of scripts/vcm3_engine.sh)
# and must give: the same schedule (VCM3SOAK_PLAN), the same tokens, stop reasons and 8 largest logits of every
# generated position in every turn of every agent and fork, the same number of prompt tokens evaluated, of tokens
# inherited by forks and snapshots and of sessions started from a snapshot, exit status 0 twice.
# Stage 1 (SMOKE=1, a few minutes): 64 agents, 2 sessions of 4 turns, shorter prompts. Stage 2: $AGENTS agents,
# $SESSIONS sessions of $ROUNDS turns. The script stops at the first stage that is not identical (exit status 1) and
# at a reference that failed; everything written so far stays in <out dir> (*.txt output, *.agents per-turn records with
# times, *.gpu.csv temperature / clock / memory every 10 s, *.diff the differing records, results.jsonl).
# Variables: AGENTS=128 SEATS=32 WAVE=32 SEED=1 SESSIONS=3 ROUNDS=8 KV_GIB=3 KV_HOST_GIB=8 FORK_SLOTS=32 REF_FORK_SLOTS=16
#   SMOKE=1 IDLE_EVICT=0 COOL_C=0 (> 0: before each run wait, up to 15 minutes, until the GPU is at or below this
#   temperature) EXTRA="" (more options for every run of vcm3_soak, e.g. "--fork-kinds 4 --cancel-kinds 0")
B=$1; M=$2; O=$3
if [ -z "$B" ] || [ -z "$M" ] || [ -z "$O" ]; then echo "usage: $0 <build dir> <model.gguf> <out dir>"; exit 2; fi
mkdir -p $O
AGENTS=${AGENTS:-128}; SEATS=${SEATS:-32}; WAVE=${WAVE:-32}; SEED=${SEED:-1}; SESSIONS=${SESSIONS:-3}; ROUNDS=${ROUNDS:-8}
KV_GIB=${KV_GIB:-3}; KV_HOST_GIB=${KV_HOST_GIB:-8}; FORK_SLOTS=${FORK_SLOTS:-32}; REF_FORK_SLOTS=${REF_FORK_SLOTS:-16}
SMOKE=${SMOKE:-1}; IDLE_EVICT=${IDLE_EVICT:-0}; COOL_C=${COOL_C:-0}; EXTRA=${EXTRA:-}
gpu() { nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader 2>/dev/null | tr -d ' '; }
cool() {
    [ "$COOL_C" -gt 0 ] || return 0
    local i t
    for i in $(seq 90); do
        t=$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader 2>/dev/null | tr -d ' ')
        [ -z "$t" ] && return 0
        [ "$t" -le "$COOL_C" ] && return 0
        sleep 10
    done
    echo "cool-down: still $t C after 15 minutes, going on"
}
field() { grep -o "\"$2\":[0-9.]*" $O/$1.txt | tail -1 | cut -d: -f2; }      # field <run> <key>: from its last JSON line that has the key
run() {
    local name=$1; shift
    cool
    echo "== $name: $* (gpu before: $(gpu))" > $O/$name.txt
    ( while :; do echo "$(date +%s),$(gpu)"; sleep 10; done ) > $O/$name.gpu.csv 2>/dev/null &
    local sampler=$!
    "$@" >> $O/$name.txt 2>&1
    echo $? > $O/$name.exit
    kill $sampler 2>/dev/null; wait $sampler 2>/dev/null
    echo "gpu after: $(gpu)" >> $O/$name.txt
    # temperature highest, clock lowest, memory highest during the run
    echo "gpu during: $(tr -d 'MHziB' < $O/$name.gpu.csv | awk -F, 'NF >= 4 { if ($2 > t) t = $2; if (c == "" || $3 < c) c = $3; if ($4 > m) m = $4 } END { printf "%s C max, %s MHz min, %s MiB max", t, c, m }')" >> $O/$name.txt
    echo "$name exit $(cat $O/$name.exit) wall $(field $name wall_s) s, $(field $name tok_s) tok/s, $(gpu) $(date +%H:%M:%S)"
}
finish() { grep -h 'VCM3SOAK_' $O/*.txt > $O/results.jsonl 2>/dev/null; echo "$1"; exit $2; }
records() { sed 's/ | .*//' $1; }                                 # a record without its times
# pair <stage> <agents> <options of the schedule...>
pair() {
    local s=$1 n=$2; shift 2
    local ref=ref_$s seats=seats_$s
    run $ref env -u HOUSHO_STATE_SEATS -u HOUSHO_NATIVE_KV_GIB -u HOUSHO_KV_HOST_GIB -u HOUSHO_KV_DISK_GIB \
        $B/vcm3_soak $M --agents $n --seed $SEED "$@" $EXTRA --wave $WAVE --fork-slots $REF_FORK_SLOTS --timing 1 --out $O/$ref.agents
    if [ "$(cat $O/$ref.exit)" != 0 ]; then finish "STOP: the reference of stage $s failed (see $O/$ref.txt)" 1; fi
    run $seats env HOUSHO_STATE_SEATS=$SEATS HOUSHO_NATIVE_KV_GIB=$KV_GIB HOUSHO_KV_HOST_GIB=$KV_HOST_GIB \
        $B/vcm3_soak $M --agents $n --seed $SEED "$@" $EXTRA --fork-slots $FORK_SLOTS --idle-evict $IDLE_EVICT --timing 1 --out $O/$seats.agents
    local lines differ extra plan same=1 k
    lines=$(wc -l < $O/$ref.agents)
    diff <(records $O/$ref.agents) <(records $O/$seats.agents) > $O/$s.diff
    differ=$(grep -c '^<' $O/$s.diff); extra=$(grep -c '^>' $O/$s.diff)   # reference records changed or missing; seats records not in the reference
    plan=yes; [ "$(grep VCM3SOAK_PLAN $O/$ref.txt)" = "$(grep VCM3SOAK_PLAN $O/$seats.txt)" ] || plan=NO
    echo "COMPARE $s, $n agents: $lines turns in the reference, $differ differ ($extra records of the seats run are not in the reference); same schedule: $plan; exits $(cat $O/$ref.exit) $(cat $O/$seats.exit)"
    for k in prompt_evaluated inherited_tokens snapshot_hits turns generated; do
        echo "  $k: reference $(field $ref $k), seats $(field $seats $k)"
        [ "$(field $ref $k)" = "$(field $seats $k)" ] || same=0
    done
    echo "  seats run: errors $(field $seats errors), state evictions/reloads $(field $seats state_evictions)/$(field $seats state_reloads) ($(field $seats state_gib_to_host)/$(field $seats state_gib_to_gpu) GiB)," \
         "page evictions/restores $(field $seats kv_evictions)/$(field $seats kv_restores) ($(field $seats kv_gib_to_host)/$(field $seats kv_gib_to_gpu) GiB)," \
         "relocations $(field $seats relocations) (state evictions/reloads they caused $(field $seats state_evictions_by_relocation)/$(field $seats state_reloads_by_relocation))," \
         "host RAM peak $(field $seats host_ram_peak_gib) GiB, GPU allocated $(field $seats gpu_allocated_gib) GiB"
    grep -h 'VCM3SOAK_WAITS\|VCM3SOAK_COVERAGE' $O/$seats.txt | sed 's/^/  /'
    grep -h '^gpu during' $O/$ref.txt $O/$seats.txt | sed 's/^/  /'
    if [ "$differ" != 0 ] || [ "$extra" != 0 ] || [ "$lines" = 0 ] || [ $plan != yes ] || [ $same != 1 ] || [ "$(cat $O/$ref.exit)$(cat $O/$seats.exit)" != 00 ]; then
        [ "$differ$extra" != 00 ] && echo "  first differing records (< reference, > seats):" && grep '^[<>]' $O/$s.diff | sort -s -k1.3,1.200 | head -8 | sed 's/^/    /'
        finish "STOP: stage $s is not identical" 1
    fi
}
if [ "$SMOKE" = 1 ]; then pair smoke 64 --sessions 2 --rounds 4 --prompt 400; fi
pair a$AGENTS $AGENTS --sessions $SESSIONS --rounds $ROUNDS
finish VCM3_SOAK_DONE 0
