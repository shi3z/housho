#!/bin/bash
# muse-int, Muse Glimmer, default kernels (tc products + fast attention), synthetic whole-model grid (tests/muse_grid.cpp):
# decode, DISTINCT sequences x 32768 with the KV RING ON (cells that do not fit without it, and one that does for comparison); 59 GiB budget
# Each timed cell waits for <= 68 C first (max 10 min); the line shows temperature, clock, memory before -> after.
S=/tmp/claude-1000/s/361883821474/scratchpad
BIN=$S/int/bin/muse_grid.v3
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
IDS=/home/shi3z/git/housho-ext/muse-study/ref/long2675.hf_ids.txt
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader"
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN
for i in $(seq 1 60); do [ "$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader)" -le 68 ] && break; sleep 10; done
( while :; do nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits; sleep 2; done > $S/int/grid/37e_int_grid_distinct_32k_ring.vram 2>/dev/null ) & smp=$!
HOUSHO_MUSE_KV_RING=1 HOUSHO_MUSE_KV_VERBOSE=1 nice -n 10 timeout 1100 $BIN $M $IDS --mode decode --kind distinct --ctx 32768 --seqs 32,64,128 --kv-gib 59 --steps 8 2>&1 | tee $S/int/grid/37e_int_grid_distinct_32k_ring.log
echo "EXIT ${PIPESTATUS[0]}"
kill $smp 2>/dev/null; wait $smp 2>/dev/null
echo "VRAM peak (memory.used, whole GPU): $(sort -n $S/int/grid/37e_int_grid_distinct_32k_ring.vram | tail -1) MiB"
echo "end $(date -Is) gpu $($Q)"
