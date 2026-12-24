#!/bin/bash
# Muse KV ring (branch muse-kv): pre-flight with a model truncated to 4 layers (3 sliding + 1 full): ring vs non-ring
# identity, clean references, fork/snapshot/eviction matrix in both modes, a short random stress with a small window.
export OMP_NUM_THREADS=8
K=/tmp/claude-1000/s/361883821474/scratchpad/kvring
BIN=$K/bin/ring_check.v1
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
IDS=/home/shi3z/git/housho-ext/muse-study/ref/long2675.hf_ids.txt
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader"
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN
run() { name=$1; shift; echo "=== $name: $*"; nice -n 10 timeout 280 $BIN $M --ids $IDS --out $K/t4 --layers 4 "$@" > $K/t4/$name.log 2>&1; echo "EXIT $name $?"; grep -E "^IDENT|^CLEAN|^MATRIX|^STRESS|EXCEPTION|DIFFERENT|NaN/Inf:|MUSE_KV_RING_CHECK|FAILED" $K/t4/$name.log | head -20; }
run ident --mode ident
run clean --mode clean --many 16
run matrix_ring1 --mode matrix --ring 1 --many 16
run matrix_ring0 --mode matrix --ring 0 --many 16
run stress_w200 --mode stress --ring 1 --window 200 --ops 800 --seed 1
echo "end $(date -Is) gpu $($Q)"
