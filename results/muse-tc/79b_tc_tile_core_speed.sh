#!/bin/bash
# Muse Glimmer, Tensor-Core kernel family on the tile layout (HOUSHO_MUSE_TC_LAYOUT=tile: the layer matrices reordered at
# load, stored blocks freed; branch muse-tc): teacher forcing against reference B and the first tc run (expected: identical
# bits), chunk and batch invariance; then greedy sample, fork and the speed grid on a cool GPU. ~19 GiB, < 14 min.
export OMP_NUM_THREADS=8
S=/tmp/claude-1000/s/361883821474/scratchpad
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
R=/home/shi3z/git/housho-ext/muse-study/ref
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader"
cool() { for i in $(seq 1 12); do t=$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader); [ "$t" -le 68 ] && break; sleep 10; done; echo "after waiting: $(date -Is) gpu $($Q)"; }
BIN=$S/tc/bin/muse_cuda_check.tc7
export HOUSHO_MUSE_GEMM=tc HOUSHO_MUSE_TC_LAYOUT=tile
rm -f $S/tc/gpu3/core.ok
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN
nice -n 10 timeout 300 $BIN $M --ref $R --cpu $S/muse2 --out $S/tc/gpu3 --other $S/tc/gpu --sections tf,chunk,batch 2>&1 | tee $S/tc/gpu3/core.log
echo "EXIT ${PIPESTATUS[0]}"
top1=$(grep -m1 "GPU vs reference B" $S/tc/gpu3/core.log | sed -n 's/.*top-1 *\([0-9.]*\) %.*/\1/p')
same=$(grep -c "other kernel family .*max |d| 0.000000" $S/tc/gpu3/core.log)
if [ -n "$top1" ] && awk "BEGIN { exit !($top1 >= 97) }" && [ "$same" = 3 ] && grep -q "BATCH INVARIANCE: bit-identical in every case" $S/tc/gpu3/core.log; then echo ok > $S/tc/gpu3/core.ok; echo "CORE OK (top-1 of the first prompt $top1 %; last-position logits identical to the first tc run on $same prompts)"; else echo "CORE NOT OK (top-1 '$top1', identical prompts '$same')"; exit 4; fi
cool
nice -n 10 timeout 470 $BIN $M --ref $R --cpu $S/muse2 --out $S/tc/gpu3 --gen-ref $S/tc/scalar_gen_ids.txt --sections gen,fork,speed --gen 200 2>&1 | tee $S/tc/gpu3/gen_speed.log
echo "EXIT ${PIPESTATUS[0]}"
echo "end $(date -Is) gpu $($Q)"
