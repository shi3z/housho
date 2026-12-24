#!/bin/bash
# muse-int, Muse Glimmer, default kernels (tc products + fast attention), synthetic whole-model grid (tests/muse_grid.cpp):
# decode, FORKS (shared K/V pages), 1..128 sequences x 2,048 / 8,192 / 32,768 / 65,536; ring off
# Each timed cell waits for <= 68 C first (max 10 min); the line shows temperature, clock, memory before -> after.
S=/tmp/claude-1000/s/361883821474/scratchpad
BIN=$S/int/bin/muse_grid.v3
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
IDS=/home/shi3z/git/housho-ext/muse-study/ref/long2675.hf_ids.txt
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader"
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN
for i in $(seq 1 60); do [ "$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader)" -le 68 ] && break; sleep 10; done
( while :; do nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits; sleep 2; done > $S/int/grid/36a_int_grid_forks.vram 2>/dev/null ) & smp=$!
 nice -n 10 timeout 1100 $BIN $M $IDS --mode decode --kind forks --kv-gib 8 --steps 8 2>&1 | tee $S/int/grid/36a_int_grid_forks.log
echo "EXIT ${PIPESTATUS[0]}"
kill $smp 2>/dev/null; wait $smp 2>/dev/null
echo "VRAM peak (memory.used, whole GPU): $(sort -n $S/int/grid/36a_int_grid_forks.vram | tail -1) MiB"
echo "end $(date -Is) gpu $($Q)"
