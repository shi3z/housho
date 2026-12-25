#!/bin/bash
# Muse KV ring, the whole model: one sequence to 32,768 positions in 1,024-row chunks, ring OFF (stops by itself before 18 minutes; the last chunk reached is in the log)
export OMP_NUM_THREADS=8
K=/tmp/claude-1000/s/361883821474/scratchpad/kvring
BIN=$K/bin/ring_check.v3
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
IDS=/home/shi3z/git/housho-ext/muse-study/ref/long2675.hf_ids.txt
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader"
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN
PAT="^IDENT|^CLEAN|^MATRIX|^STRESS|^CAP|^REUSE|^CTX|^GEN|^gen:|STOPPED|positions: last chunk|EXCEPTION|DIFFERENT|NaN/Inf:|MUSE_KV_RING_CHECK|FAILED|FAULT"
# run DIR NAME TIMEOUT args...: log in $K/DIR/NAME.log; the peak of memory.used is sampled every 2 s
run() { dir=$1; name=$2; to=$3; shift 3; echo "=== $name: $*"; ( while :; do nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits; sleep 2; done > $K/$dir/$name.vram 2>/dev/null ) & smp=$!
  nice -n 10 timeout $to $BIN $M --ids $IDS --out $K/$dir "$@" > $K/$dir/$name.log 2>&1; rc=$?; kill $smp 2>/dev/null; wait $smp 2>/dev/null
  echo "EXIT $name $rc $(date -Is) gpu $($Q); VRAM peak (memory.used, whole GPU) $(sort -n $K/$dir/$name.vram | tail -1) MiB"; grep -E "$PAT" $K/$dir/$name.log | cut -c1-700 | head -30; }
run full ctx32k_full_ring0 1170 --mode ctx --ring 0 --ctx 32768 --budget 1080 --tag full
echo "end $(date -Is) gpu $($Q)"
