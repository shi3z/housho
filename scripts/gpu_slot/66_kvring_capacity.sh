#!/bin/bash
# Muse KV ring: (g) measured capacity, 61.6 GiB pool (19,400 pages of 52 planes), model truncated to 4 layers (the pages do not depend on the depth)
export OMP_NUM_THREADS=8
K=/tmp/claude-1000/s/361883821474/scratchpad/kvring
BIN=$K/bin/ring_check.v2
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
IDS=/home/shi3z/git/housho-ext/muse-study/ref/long2675.hf_ids.txt
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader"
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN
PAT="^IDENT|^CLEAN|^MATRIX|^STRESS|^CAP|EXCEPTION|DIFFERENT|NaN/Inf:|MUSE_KV_RING_CHECK|FAILED|FAULT"
run() { dir=$1; name=$2; to=$3; shift 3; echo "=== $name: $*"; nice -n 10 timeout $to $BIN $M --ids $IDS --out $K/$dir "$@" > $K/$dir/$name.log 2>&1; echo "EXIT $name $? $(date -Is) gpu $($Q)"; grep -E "$PAT" $K/$dir/$name.log | cut -c1-600 | head -24; }
for ctx in 8192 32768; do for ring in 0 1; do run cap cap_${ctx}_ring$ring 260 --layers 4 --mode cap --ctx $ctx --ring $ring; done; done
echo "end $(date -Is) gpu $($Q)"
