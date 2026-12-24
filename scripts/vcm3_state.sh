#!/bin/bash
# VCM3 step 1: state blocks of 64 / 128 / 256 logical agents on 32 physical slots (tests/vcm3_state_swap.cu).
#   scripts/vcm3_state.sh <build dir> <out dir>
# host: all blocks in pinned host memory. file: only 32 blocks' worth of agents on the host, the rest on the SSD file
# (isolates the SSD cost). No model, no KV pages.
set -u
BIN=$1; OUT=$2; mkdir -p $OUT
DISK=${VCM_DISK_PATH:-$HOME/.cache/housho-vcm3-state.bin}
for N in 64 128 256; do
    $BIN/vcm3_state_swap --slots 32 --agents $N --swaps 3000 > $OUT/host_a$N.txt 2>&1; echo $? > $OUT/host_a$N.exit
    $BIN/vcm3_state_swap --slots 32 --agents $N --swaps 600 --host-agents 32 --disk $DISK > $OUT/file_a$N.txt 2>&1; echo $? > $OUT/file_a$N.exit
    echo "a$N host exit $(cat $OUT/host_a$N.exit) file exit $(cat $OUT/file_a$N.exit) temp $(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader)"
done
grep -h "VCM3STATE_RESULT\|ALL EXACT\|FAILED" $OUT/*.txt
echo VCM3_STATE_DONE
