#!/bin/bash
# Load matrix of the memory tiers and the scheduler: contexts x context length x mode, one process per cell.
#   scripts/vcm_matrix.sh <model.gguf> <build dir> <out dir> <phase> [seconds]
# phase: check  - exactness and bookkeeping tests of the tiers, also with host memory and file deliberately too small
#        tight  - scheduler-level load with a small GPU pool, host tier and file: constant eviction and restore,
#                 page bookkeeping checked after every operation (HOUSHO_KV_CHECK)
#        steady - 4, 8, 16, 32, 64, 128 contexts (in this order) x 8K/32K/64K, no compaction: eviction and restore only
#        rotate - the cells that do not fit on the GPU, with a rotation quantum of 16, 64 and 256 generated tokens
#        rebuild- two cells with compaction at the context limit (the context is evaluated again)
#        long   - one cell for a long time (AGENTS, CTX, RT from the environment)
# steady, rotate and tight stop at the first cell that fails (exit status, error in the result, timeout): no larger
# number of contexts is run after an anomaly.
# GPU pool 12 GiB (what is left beside the model on the 80 GB card); pinned host memory and the file are sized per
# cell from what the contexts need, host memory first (at most HOST_MAX GiB, default 80), the rest on the file.
# A cell that already has a result is skipped; a cell that fails or times out keeps its output and exit status.
set -u
MODEL=$1; BIN=$2; OUT=$3; PHASE=$4; SEC=${5:-120}
mkdir -p $OUT
TOK=$OUT/tokens.txt; [ -e $TOK ] || python3 -c "print(' '.join(str(1000+(i*7919)%9000) for i in range(200000)))" > $TOK
DISK=${VCM_DISK_PATH:-$HOME/.cache/housho-vcm-matrix.pages}
mkdir -p "$(dirname "$DISK")"
cool() {   # start every cell from a comparable temperature: wait (at most 3 min) until the GPU is at or below 70 C
    for i in $(seq 36); do [ "$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader)" -le 70 ] && break; sleep 5; done
}
cell() {   # agents ctx mode rotate_tokens seconds [extra bench arguments]; returns 1 if the cell failed
    local A=$1 C=$2 MODE=$3 RT=$4 S=$5; shift 5
    local N=${MODE}_a${A}_ctx${C}_rt${RT}${SUFFIX:-}
    # MAX_AGENTS: cells above it are not run (recorded in cells.log, no result file). 128 sequence slots do not fit beside a
    # 12 GiB pool: every slot has its recurrent state on the GPU from the start (58.6 MiB each), see steady_a128_ctx8192_rt0.
    if [ $A -gt ${MAX_AGENTS:-128} ]; then echo "$(date -Is) $N not run: more than MAX_AGENTS=${MAX_AGENTS} agents" >> $OUT/cells.log; echo "$N not run (MAX_AGENTS=${MAX_AGENTS})"; return 0; fi
    if [ ! -e $OUT/$N.exit ]; then
        local POOL=${KV_GIB:-12}
        local FILL=$(( C - (C / 2 < 8000 ? C / 2 : 8000) ))
        local NEED=$(( A * C * 27 / 1048576 + 2 ))               # GiB if every context grows to its limit
        local HOST=$(( NEED > POOL ? NEED - POOL + 2 : 2 )); local DSK=0
        if [ $HOST -gt ${HOST_MAX:-80} ]; then DSK=$(( HOST - ${HOST_MAX:-80} + 4 )); HOST=${HOST_MAX:-80}; fi
        cool
        nvidia-smi --query-gpu=timestamp,temperature.gpu,clocks.sm,power.draw,memory.used,clocks_throttle_reasons.active --format=csv -l 5 > $OUT/$N.gpu.csv 2>/dev/null &
        local SMI=$!
        echo "$(date -Is) $N pool ${POOL} GiB host ${HOST} GiB disk ${DSK} GiB fill $FILL" >> $OUT/cells.log
        local T0=$(date +%s)
        HOUSHO_NATIVE_KV_GIB=$POOL HOUSHO_KV_HOST_GIB=$HOST HOUSHO_KV_DISK_GIB=$DSK HOUSHO_KV_DISK_PATH=$DISK HOUSHO_NATIVE_BATCH=1024 HOUSHO_MOE_GROUP=16 \
            timeout -k 30 $(( S + 1500 )) $BIN/bench_vcm_matrix "$MODEL" $TOK --agents $A --ctx $C --fill $FILL --mode $MODE --rotate-tokens $RT --seconds $S \
            --label $N --csv $OUT/$N.steps.csv "$@" > $OUT/$N.txt 2>&1
        echo $? > $OUT/$N.exit
        echo "$(( $(date +%s) - T0 ))" > $OUT/$N.wall_s          # end to end: load, initial prompt, setup copies, window, file I/O
        kill $SMI 2>/dev/null
        rm -f "$DISK"
        echo "$N exit $(cat $OUT/$N.exit) wall $(cat $OUT/$N.wall_s) s: $(grep -E '^VCM' $OUT/$N.txt | cut -c1-200)"
    fi
    [ "$(cat $OUT/$N.exit)" = 0 ] && grep -q '^VCM .*"errors":0,' $OUT/$N.txt
}
stop() { echo "ANOMALY in $1: no further cells of phase $PHASE are run"; echo "VCM_MATRIX_${PHASE}_STOPPED"; exit 1; }
case $PHASE in
check)
    run() { local N=$1; shift; [ -e $OUT/$N.exit ] && return; timeout -k 30 ${TMO:-1800} "$@" > $OUT/$N.txt 2>&1; echo $? > $OUT/$N.exit; echo "$N exit $(cat $OUT/$N.exit): $(tail -1 $OUT/$N.txt | cut -c1-160)"; }
    export HOUSHO_KV_DISK_PATH=$DISK
    run kv_stress_host $BIN/native_kv_stress "$MODEL" --ops 2000 --seed 1 --layers 4
    run kv_stress_disk $BIN/native_kv_stress "$MODEL" --ops 2000 --seed 2 --disk 1 --layers 4
    for SEED in 3 4 5; do run kv_stress_tight_s$SEED $BIN/native_kv_stress "$MODEL" --ops 3000 --seed $SEED --disk 2 --layers 4; done
    run kv_stress_tight_2ctx $BIN/native_kv_stress "$MODEL" --ops 3000 --seed 6 --disk 2 --pool-contexts 2 --layers 4
    # one engine per process: a second full model does not fit beside the first
    for LEN in 8192 32768; do run kv_tier_check_$LEN $BIN/native_kv_tier_check "$MODEL" $TOK --lengths $LEN; done
    run kv_partial_restore $BIN/native_kv_partial_restore "$MODEL" --layers 4
    run vcm_disk_check $BIN/vcm_disk_check "$MODEL"
    # device memory errors (out of bounds, use of freed memory) under the tight tiers; slow, so fewer operations
    TMO=3000 run memcheck_stress_tight /usr/local/cuda/bin/compute-sanitizer --tool memcheck --error-exitcode 9 $BIN/native_kv_stress "$MODEL" --ops 250 --seed 7 --disk 2 --layers 4
    rm -f "$DISK" ;;
tight)
    # pool for about 5 contexts of 24,768 positions, host memory for about 3 more, the rest on the file
    export HOUSHO_KV_CHECK=1
    KV_GIB=3 HOST_MAX=2 SUFFIX=_tight cell 12 32768 steady 0 $SEC || stop tight_rt0
    KV_GIB=3 HOST_MAX=2 SUFFIX=_tight cell 12 32768 steady 16 $SEC || stop tight_rt16
    KV_GIB=3 HOST_MAX=2 SUFFIX=_tight cell 12 32768 rebuild 16 $SEC || stop tight_rebuild ;;
steady)
    for A in 4 8 16 32 64 128; do for C in 8192 32768 65536; do cell $A $C steady 0 $SEC || stop "a$A ctx$C"; done; done ;;
rotate)
    for AC in "16 65536" "32 65536" "64 32768" "64 65536" "128 65536"; do for RT in 16 64 256; do cell $AC steady $RT $SEC || stop "$AC rt$RT"; done; done ;;
rebuild)
    cell 16 8192 rebuild 0 $SEC; cell 16 65536 rebuild 0 $SEC ;;
long)
    cell ${AGENTS:-32} ${CTX:-65536} ${MODE:-steady} ${RT:-64} $SEC ;;
esac
echo "VCM_MATRIX_${PHASE}_DONE"
