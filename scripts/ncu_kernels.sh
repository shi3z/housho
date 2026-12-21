#!/bin/bash
# Nsight Compute on the kernels that hold most of a decode step: throughput of device memory, SM use, occupancy,
# registers. One kernel per process (the profiler slows every profiled launch), launches of the prompt and of the
# warm-up steps skipped.   scripts/ncu_kernels.sh <model.gguf> <build dir> <out dir> [batches]
set -u
MODEL=$1; BIN=$2; OUT=$3; BATCHES=${4:-"1 16"}
mkdir -p "$OUT"
TOK=$OUT/tokens.txt; [ -e $TOK ] || python3 -c "print(' '.join(str(1000+(i*7919)%9000) for i in range(200000)))" > $TOK
# kernel, launches per step (from the Nsight Systems breakdown)
for KP in "q8_dense 496" "moe_expert_iq3 94" "k_gdn_update_run 36" "moe_router 48" "k_dot 240" "moe_topk 48" "moe_group 48" "moe_expert 45"; do
    set -- $KP; K=$1; PER=$2
    for B in $BATCHES; do
        N=${K}_b$B
        n=0; while [ "$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader)" -gt 70 ] && [ $n -lt 36 ]; do sleep 5; n=$((n+1)); done
        # skipped: the prompt (one step of 512 tokens) and 6 steps before the measured ones
        timeout 1200 /usr/local/cuda/bin/ncu --kill 1 --kernel-name regex:"^$K\$" --launch-skip $(( PER * 8 )) --launch-count $(( PER > 100 ? 100 : PER )) \
            --section SpeedOfLight --section MemoryWorkloadAnalysis --section Occupancy --section LaunchStats --section SchedulerStats --csv \
            "$BIN/native_cuda_profile" "$MODEL" "$TOK" --batch $B --context 512 --steps 12 > "$OUT/$N.csv" 2> "$OUT/$N.err"
        echo "$N exit $? temp $(nvidia-smi --query-gpu=temperature.gpu,clocks.sm --format=csv,noheader) lines $(wc -l < $OUT/$N.csv)"
    done
done
echo NCU_DONE
