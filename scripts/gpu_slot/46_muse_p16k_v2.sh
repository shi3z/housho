#!/bin/bash
# Muse Glimmer on the GPU, the whole model: 1,024-row prompt chunks up to 17,408 positions, then 1-row steps; the last
# position as a 1-row step against the same position inside a chunk. About 20 GiB of VRAM, about 8 minutes (second version: the comparison uses a fork before the last chunk).
export OMP_NUM_THREADS=8
S=/tmp/claude-1000/s/361883821474/scratchpad/muse2
BIN=${MUSE_CHECK_BIN:-$S/bin/muse_cuda_check.v2}
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
R=/home/shi3z/git/housho-ext/muse-study/ref
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader"
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN
if [ ! -f $S/gpu/core.ok ]; then echo "SKIPPED: the core check (40) did not pass"; exit 4; fi
nice -n 10 timeout 870 $BIN $M --ref $R --cpu $S --out $S/gpu --sections p16k 2>&1 | tee $S/gpu/p16k_v2.log
echo "EXIT ${PIPESTATUS[0]}"
echo "end $(date -Is) gpu $($Q)"
