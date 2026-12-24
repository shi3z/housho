#!/bin/bash
# Linear-layer kernel families on ffn_up and ffn_down of layer 0 (branch muse-tc): block-term tilings and grid order added. ~2 GiB, ~6 min.
export OMP_NUM_THREADS=8
S=/tmp/claude-1000/s/361883821474/scratchpad
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
R=/home/shi3z/git/housho-ext/muse-study/ref
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader"
cool() { for i in $(seq 1 60); do t=$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader); [ "$t" -le 68 ] && break; sleep 10; done; echo "after waiting: $(date -Is) gpu $($Q)"; }
BIN=$S/tc/bin/muse_gemm_bench.v9
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN; cool
nice -n 10 timeout 840 $BIN $M blk.0.ffn_up.weight blk.0.ffn_down.weight
echo "EXIT $?"
echo "end $(date -Is) gpu $($Q)"
