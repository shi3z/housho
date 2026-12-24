#!/bin/bash
# Muse Glimmer attention and page pool at a context of 100,352 positions, with a model truncated to its first 4 layers
# (3 sliding, 1 full; values are not the model's): 1,024-row chunks, then 1-row steps, in the fixed workspace.
# About 8 GiB of VRAM, about 10 minutes.
export OMP_NUM_THREADS=8
S=/tmp/claude-1000/s/361883821474/scratchpad/muse2
BIN=${MUSE_CHECK_BIN:-$S/bin/muse_cuda_check.v1}
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
R=/home/shi3z/git/housho-ext/muse-study/ref
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader"
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN
if [ ! -f $S/gpu/core.ok ]; then echo "SKIPPED: the core check (40) did not pass"; exit 4; fi
nice -n 10 timeout 870 $BIN $M --ref $R --cpu $S --out $S/gpu --sections long --layers 4 2>&1 | tee $S/gpu/long.log
echo "EXIT ${PIPESTATUS[0]}"
echo "end $(date -Is) gpu $($Q)"
