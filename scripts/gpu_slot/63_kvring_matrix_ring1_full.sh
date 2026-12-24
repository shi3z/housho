#!/bin/bash
# Muse KV ring: (b, c, d, e) fork / snapshot / eviction matrix with the ring ON against the clean executions, the whole model, poison and table check on
export OMP_NUM_THREADS=8
K=/tmp/claude-1000/s/361883821474/scratchpad/kvring
BIN=$K/bin/ring_check.v2
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
IDS=/home/shi3z/git/housho-ext/muse-study/ref/long2675.hf_ids.txt
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader"
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN
PAT="^IDENT|^CLEAN|^MATRIX|^STRESS|^CAP|EXCEPTION|DIFFERENT|NaN/Inf:|MUSE_KV_RING_CHECK|FAILED|FAULT"
run() { dir=$1; name=$2; to=$3; shift 3; echo "=== $name: $*"; nice -n 10 timeout $to $BIN $M --ids $IDS --out $K/$dir "$@" > $K/$dir/$name.log 2>&1; echo "EXIT $name $? $(date -Is) gpu $($Q)"; grep -E "$PAT" $K/$dir/$name.log | cut -c1-600 | head -24; }
if ! grep -q "MUSE_KV_RING_CHECK clean ok" $K/full/clean.log; then echo "SKIPPED: no clean references"; exit 4; fi
run full matrix_ring1 1150 --mode matrix --ring 1 --many 4
echo "end $(date -Is) gpu $($Q)"
