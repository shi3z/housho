#!/bin/bash
# Muse Glimmer on the GPU, core check (branch muse): teacher forcing of the three reference prompts against reference B
# and the in-tree CPU reference, residual per layer, chunking and batch invariance. About 19 GiB of VRAM, 6-10 minutes.
export OMP_NUM_THREADS=8
S=/tmp/claude-1000/s/361883821474/scratchpad/muse2
BIN=${MUSE_CHECK_BIN:-$S/bin/muse_cuda_check.v1}
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
R=/home/shi3z/git/housho-ext/muse-study/ref
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader"
mkdir -p $S/gpu; rm -f $S/gpu/core.ok
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN
nice -n 10 timeout 850 $BIN $M --ref $R --cpu $S --out $S/gpu --sections tf,chunk,batch 2>&1 | tee $S/gpu/core.log
echo "EXIT ${PIPESTATUS[0]}"
# the later scripts run only if the first prompt agrees with the reference
top1=$(grep -m1 "GPU vs reference B" $S/gpu/core.log | sed -n 's/.*top-1 *\([0-9.]*\) %.*/\1/p')
if [ -n "$top1" ] && awk "BEGIN { exit !($top1 >= 97) }"; then echo ok > $S/gpu/core.ok; echo "CORE OK (top-1 of the first prompt $top1 %)"; else echo "CORE NOT OK (top-1 '$top1')"; fi
echo "end $(date -Is) gpu $($Q)"
