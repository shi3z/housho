#!/bin/bash
# Load matrix of the memory tiers and the scheduler: contexts x context length x mode, one process per cell.
#   scripts/vcm_matrix.sh <model.gguf> <build dir> <out dir> <phase> [seconds]
# phase: check  - exactness and bookkeeping tests of the tiers (minutes)
#        steady - 4..128 contexts x 8K/32K/64K, no compaction: eviction and restore only
#        rotate - the cells of steady that do not fit on the GPU, with rotation (quantum 20 s)
#        rebuild- a subset with compaction at the context limit (the context is evaluated again)
#        long   - one cell for a long time (AGENTS, CTX, ROTATE from the environment)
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
cell() {   # agents ctx mode rotate seconds [extra bench arguments]
    local A=$1 C=$2 MODE=$3 ROT=$4 S=$5; shift 5
    local N=${MODE}_a${A}_ctx${C}_rot${ROT}
    [ -e $OUT/$N.exit ] && return
    local FILL=$(( C - (C / 2 < 8000 ? C / 2 : 8000) ))
    local NEED=$(( A * C * 27 / 1048576 + 2 ))                   # GiB if every context grows to its limit
    local HOST=$(( NEED > 12 ? NEED - 12 + 2 : 2 )); local DSK=0
    if [ $HOST -gt ${HOST_MAX:-80} ]; then DSK=$(( HOST - ${HOST_MAX:-80} + 4 )); HOST=${HOST_MAX:-80}; fi
    cool
    nvidia-smi --query-gpu=timestamp,temperature.gpu,clocks.sm,power.draw,memory.used,clocks_throttle_reasons.active --format=csv -l 5 > $OUT/$N.gpu.csv 2>/dev/null &
    local SMI=$!
    echo "$(date -Is) $N host ${HOST} GiB disk ${DSK} GiB fill $FILL" >> $OUT/cells.log
    HOUSHO_NATIVE_KV_GIB=12 HOUSHO_KV_HOST_GIB=$HOST HOUSHO_KV_DISK_GIB=$DSK HOUSHO_KV_DISK_PATH=$DISK HOUSHO_NATIVE_BATCH=1024 HOUSHO_MOE_GROUP=16 \
        timeout -k 30 $(( S + 1500 )) $BIN/bench_vcm_matrix "$MODEL" $TOK --agents $A --ctx $C --fill $FILL --mode $MODE --rotate $ROT --seconds $S \
        --label $N --csv $OUT/$N.steps.csv "$@" > $OUT/$N.txt 2>&1
    echo $? > $OUT/$N.exit
    kill $SMI 2>/dev/null
    rm -f "$DISK"
    echo "$N exit $(cat $OUT/$N.exit): $(grep -E '^VCM' $OUT/$N.txt | cut -c1-200)"
}
case $PHASE in
check)
    run() { local N=$1; shift; [ -e $OUT/$N.exit ] && return; timeout -k 30 1800 "$@" > $OUT/$N.txt 2>&1; echo $? > $OUT/$N.exit; echo "$N exit $(cat $OUT/$N.exit): $(tail -1 $OUT/$N.txt | cut -c1-160)"; }
    run kv_stress_host $BIN/native_kv_stress "$MODEL" --ops 2000 --seed 1 --layers 4
    HOUSHO_KV_DISK_PATH=$DISK run kv_stress_disk $BIN/native_kv_stress "$MODEL" --ops 2000 --seed 2 --disk 1 --layers 4
    run kv_tier_check $BIN/native_kv_tier_check "$MODEL" $TOK --lengths 8192,32768
    run kv_partial_restore $BIN/native_kv_partial_restore "$MODEL"
    rm -f "$DISK"
    [ -e $OUT/vcm_disk_check.exit ] || { HOUSHO_KV_DISK_PATH=$DISK timeout -k 30 1800 $BIN/vcm_disk_check "$MODEL" > $OUT/vcm_disk_check.txt 2>&1; echo $? > $OUT/vcm_disk_check.exit; rm -f "$DISK"; }
    echo "vcm_disk_check exit $(cat $OUT/vcm_disk_check.exit): $(tail -1 $OUT/vcm_disk_check.txt)" ;;
steady)
    for C in 8192 32768 65536; do for A in 4 8 16 32 64 128; do cell $A $C steady 0 $SEC; done; done ;;
rotate)
    for AC in "128 8192" "32 32768" "64 32768" "128 32768" "16 65536" "32 65536" "64 65536" "128 65536"; do cell $AC steady 20 $SEC; done ;;
rebuild)
    for AC in "16 8192" "64 8192" "4 65536" "16 65536" "64 65536"; do cell $AC rebuild 0 $SEC; done
    cell 16 65536 rebuild 20 $SEC ;;
long)
    cell ${AGENTS:-32} ${CTX:-65536} ${MODE:-steady} ${ROTATE:-20} $SEC ;;
esac
echo "VCM_MATRIX_${PHASE}_DONE"
