#!/bin/bash
# muse-int, tc + fast attention, whole model: greedy generation of 5,700 one-row steps from a 600-token prompt (crosses the
# 2,048 window and many page trims), ring off then ring on: tokens and logits hashes of every step must be equal.
export OMP_NUM_THREADS=8
S=/tmp/claude-1000/s/361883821474/scratchpad; K=$S/int/ring
BIN=$S/int/bin/muse_kv_ring_check.v2
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
IDS=/home/shi3z/git/housho-ext/muse-study/ref/long2675.hf_ids.txt
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader"
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN
PAT="^IDENT|^CLEAN|^MATRIX|^STRESS|^CAP|^REUSE|^CTX|^GEN|^gen:|STOPPED|EXCEPTION|DIFFERENT|NaN/Inf:|MUSE_KV_RING_CHECK|FAILED|FAULT"
run() { dir=$1; name=$2; to=$3; shift 3; echo "=== $name: $*"; nice -n 10 timeout $to $BIN $M --ids $IDS --out $K/$dir "$@" > $K/$dir/$name.log 2>&1; echo "EXIT $name $? $(date -Is) gpu $($Q)"; grep -E "$PAT" $K/$dir/$name.log | cut -c1-600 | head -24; }
run full gen_full_ring0 540 --mode gen --ring 0 --steps 5700 --tag full
run full gen_full_ring1 540 --mode gen --ring 1 --steps 5700 --tag full
echo "end $(date -Is) gpu $($Q)"
