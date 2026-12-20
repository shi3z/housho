#!/bin/bash
# Several agents holding long contexts (56,000 to 64,000 positions each) in a positional pool that cannot hold
# them all: eviction to host memory, restore, PCIe volume, memory waits, rebuilds.
#   scripts/vcm_load.sh <model.gguf> [build dir] [agents list] [seconds]
# Pool 12 GiB on the GPU (about 455,000 positions: eight such contexts), 40 GiB pinned host memory.
set -u
MODEL=$1; BIN=${2:-build-native}; AG=${3:-"4 8 16"}; SEC=${4:-300}
OUT=results/native_cuda/vcm_load; mkdir -p $OUT
TOK=$OUT/tokens.txt; [ -e $TOK ] || python3 -c "print(' '.join(str(1000+(i*7919)%9000) for i in range(200000)))" > $TOK
for A in $AG; do
    N=a${A}_ctx64k
    [ -e $OUT/$N.exit ] && continue
    nvidia-smi --query-gpu=timestamp,temperature.gpu,clocks.sm,power.draw,memory.used --format=csv -l 5 > $OUT/$N.gpu.csv 2>/dev/null &
    SMI=$!
    ( while sleep 5; do echo "$(date +%s) $(grep -E 'MemAvailable' /proc/meminfo | tr -s ' ' | cut -d' ' -f2)"; done ) > $OUT/$N.hostmem.txt &
    HM=$!
    HOUSHO_NATIVE_KV_GIB=12 HOUSHO_KV_HOST_GIB=40 HOUSHO_NATIVE_BATCH=1024 HOUSHO_MOE_GROUP=16 timeout 7200 $BIN/bench_sched_mix "$MODEL" $TOK \
        --agents $A --seconds $SEC --budget 64000 --rebuild 56000 --tool 400 --gen 300 --tool-wait 8 --prefill-chunk 1024 --csv $OUT/$N.steps.csv > $OUT/$N.txt 2>&1
    echo $? > $OUT/$N.exit
    kill $SMI $HM 2>/dev/null
    echo "$N exit $(cat $OUT/$N.exit): $(grep -E '^RESULT|^MEMORY' $OUT/$N.txt | cut -c1-300)"
done
echo VCM_LOAD_DONE
