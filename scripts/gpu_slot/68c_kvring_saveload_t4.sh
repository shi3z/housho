#!/bin/bash
# Muse KV ring, 4-layer model: the test-only save / load of a sequence (used to continue the full-depth 32K run in a second process): 0-4,096 saved, 4,096-8,192 continued, hashes against the uninterrupted run of script 65b
export OMP_NUM_THREADS=8
K=/tmp/claude-1000/s/361883821474/scratchpad/kvring
BIN=$K/bin/ring_check.v4
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
IDS=/home/shi3z/git/housho-ext/muse-study/ref/long2675.hf_ids.txt
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader"
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN
PAT="^IDENT|^CLEAN|^MATRIX|^STRESS|^CAP|^REUSE|^CTX|^GEN|^gen:|STOPPED|positions: last chunk|EXCEPTION|DIFFERENT|NaN/Inf:|MUSE_KV_RING_CHECK|FAILED|FAULT"
# run DIR NAME TIMEOUT args...: log in $K/DIR/NAME.log; the peak of memory.used is sampled every 2 s
run() { dir=$1; name=$2; to=$3; shift 3; echo "=== $name: $*"; ( while :; do nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits; sleep 2; done > $K/$dir/$name.vram 2>/dev/null ) & smp=$!
  nice -n 10 timeout $to $BIN $M --ids $IDS --out $K/$dir "$@" > $K/$dir/$name.log 2>&1; rc=$?; kill $smp 2>/dev/null; wait $smp 2>/dev/null
  echo "EXIT $name $rc $(date -Is) gpu $($Q); VRAM peak (memory.used, whole GPU) $(sort -n $K/$dir/$name.vram | tail -1) MiB"; grep -E "$PAT" $K/$dir/$name.log | cut -c1-700 | head -30; }
rm -f $K/state/ctx_state_ring?.bin
run t4 ctx_t4A 200 --layers 4 --mode ctx --ring 2 --ctx 4096 --tag t4A --state $K/state
run t4 ctx_t4B 200 --layers 4 --mode ctx --ring 2 --ctx 8192 --from 4096 --tag t4B --state $K/state
for r in 0 1; do grep -E "^(c(5120|6144|7168|8192)|f8192_[0-7]) " $K/t4/ctx_t4_ring$r.txt > $K/t4/ctx_t4_ring$r.part; n=$(wc -l < $K/t4/ctx_t4B_ring$r.txt); if cmp -s $K/t4/ctx_t4_ring$r.part $K/t4/ctx_t4B_ring$r.txt && [ "$n" = 12 ]; then echo "SAVELOAD ring=$r: $n entries of the continued run identical to the uninterrupted run"; else echo "SAVELOAD ring=$r FAILED ($n entries)"; fi; done
rm -f $K/state/ctx_state_ring?.bin
echo "end $(date -Is) gpu $($Q)"
