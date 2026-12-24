#!/bin/bash
# Muse Glimmer on the GPU: the first speed numbers again on a cool GPU (the run inside 41 started at 84 C with the
# clock already reduced). Waits up to 4 minutes for 55 C, then about 2 minutes. About 19 GiB of VRAM.
export OMP_NUM_THREADS=8
S=/tmp/claude-1000/s/361883821474/scratchpad/muse2
BIN=${MUSE_CHECK_BIN:-$S/bin/muse_cuda_check.v1}
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
R=/home/shi3z/git/housho-ext/muse-study/ref
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader"
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN
if [ ! -f $S/gpu/core.ok ]; then echo "SKIPPED: the core check (40) did not pass"; exit 4; fi
for i in $(seq 1 24); do t=$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader); [ "$t" -le 55 ] && break; sleep 10; done
echo "after waiting: $(date -Is) gpu $($Q)"
nice -n 10 timeout 400 $BIN $M --ref $R --cpu $S --out $S/gpu --sections speed --gen 8 2>&1 | tee $S/gpu/speed.log
echo "EXIT ${PIPESTATUS[0]}"
echo "end $(date -Is) gpu $($Q)"
