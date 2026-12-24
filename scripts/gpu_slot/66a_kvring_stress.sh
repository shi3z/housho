#!/bin/bash
# Muse KV ring: (f) random stress with a shadow reference, model truncated to 4 layers; then the negative controls (must FAIL)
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
run t4 stress_w200_s2 420 --layers 4 --mode stress --ring 1 --window 200 --ops 4000 --seed 2
run t4 stress_w200_ring0_s4 150 --layers 4 --mode stress --ring 0 --window 200 --ops 1200 --seed 4
echo "--- negative controls: each of the three must end FAILED / EXCEPTION"
run neg counts 100 --layers 4 --mode stress --ring 1 --window 200 --ops 300 --seed 1 --fault counts
run neg early 100 --layers 4 --mode stress --ring 1 --window 200 --ops 300 --seed 1 --fault early
run neg stale 100 --layers 4 --mode stress --ring 1 --window 200 --ops 300 --seed 1 --fault stale
echo "end $(date -Is) gpu $($Q)"
