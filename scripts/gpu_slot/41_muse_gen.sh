#!/bin/bash
# Muse Glimmer on the GPU: greedy generation of 200 tokens (text, comparison with the CPU reference's continuation),
# fork / copy on write / host tier, first speed numbers. About 19 GiB of VRAM, about 3 minutes.
export OMP_NUM_THREADS=8
S=/tmp/claude-1000/s/361883821474/scratchpad/muse2
BIN=${MUSE_CHECK_BIN:-$S/bin/muse_cuda_check.v1}
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
R=/home/shi3z/git/housho-ext/muse-study/ref
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader"
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN
if [ ! -f $S/gpu/core.ok ]; then echo "SKIPPED: the core check (40) did not pass"; exit 4; fi
nice -n 10 timeout 600 $BIN $M --ref $R --cpu $S --out $S/gpu --sections gen,fork,speed --gen 200 2>&1 | tee $S/gpu/gen.log
echo "EXIT ${PIPESTATUS[0]}"
echo "end $(date -Is) gpu $($Q)"
