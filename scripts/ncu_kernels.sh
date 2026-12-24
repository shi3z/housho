#!/bin/bash
# Nsight Compute on the kernels that hold most of a decode step: throughput of device memory, SM use, occupancy,
# registers. One kernel per process (the profiler slows every profiled launch), launches of the prompt and of the
# warm-up steps skipped.   scripts/ncu_kernels.sh <model.gguf> <build dir> <out dir> [batches]
set -u
MODEL=$1; BIN=$2; OUT=$3; BATCHES=${4:-"1 16"}
mkdir -p "$OUT"
TOK=$OUT/tokens.txt; [ -e $TOK ] || python3 -c "print(' '.join(str(1000+(i*7919)%9000) for i in range(200000)))" > $TOK
# kernel, launches per step (from the Nsight Systems breakdown), batch sizes
SEC="--section SpeedOfLight --section MemoryWorkloadAnalysis --section MemoryWorkloadAnalysis_Tables --section ComputeWorkloadAnalysis --section Occupancy --section LaunchStats --section WarpStateStats --section SchedulerStats --section InstructionStats"
while read K PER BS; do
    for B in $BS; do
        N=${K}_b$B
        [ -e "$OUT/$N.exit" ] && continue
        n=0; while [ "$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader)" -gt 70 ] && [ $n -lt 36 ]; do sleep 5; n=$((n+1)); done
        # skipped: the prompt (one step of 512 tokens) and 7 steps before the measured ones
        timeout 1200 /usr/local/cuda/bin/ncu --kill 1 --kernel-name regex:"^$K\$" --launch-skip $(( PER * 8 )) --launch-count $(( PER > 100 ? 100 : PER )) $SEC --csv \
            "$BIN/native_cuda_profile" "$MODEL" "$TOK" --batch $B --context 512 --steps 12 > "$OUT/$N.csv" 2> "$OUT/$N.err"
        echo $? > "$OUT/$N.exit"
        echo "$N exit $(cat $OUT/$N.exit) temp $(nvidia-smi --query-gpu=temperature.gpu,clocks.sm,clocks_throttle_reasons.active --format=csv,noheader) lines $(wc -l < $OUT/$N.csv)"
    done
done <<'T'
q8_dense 496 1 4 8 16 32
k_gdn_update_run 36 1 4 8 16 32
moe_expert_iq3 94 1 4 8 16 32
moe_router 48 1 32
moe_topk 48 1 32
moe_group 48 1 32
k_dot 240 1 32
moe_expert 45 32
T
echo NCU_DONE
