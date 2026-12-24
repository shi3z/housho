#!/bin/bash
# muse-int, tc + fast attention, ALL 52 LAYERS: one sequence to 65,536 positions in 1,024-row chunks with the ring off
# (a clean execution) and with the ring on, in one process (--ring 2): hash of the last row of every chunk equal; at
# 2,048 / 8,192 / 32,768 / 65,536 a fork decodes 8 rows greedily. HOUSHO_MUSE_KV_CHECK=1: before every step the device
# page tables are read: every entry in a row's read range must be a held page, and the pages one row reads in one
# sliding layer are counted (bound: 33 pages = the window). Freed pages are poisoned (NaN). Up to 25 minutes.
export OMP_NUM_THREADS=8
S=/tmp/claude-1000/s/361883821474/scratchpad; K=$S/int/ring65
BIN=$S/int/bin/muse_kv_ring_check.v4
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
IDS=/home/shi3z/git/housho-ext/muse-study/ref/long2675.hf_ids.txt
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader"
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN
export HOUSHO_MUSE_KV_CHECK=1 HOUSHO_KV_POISON=1
nice -n 10 timeout 1500 $BIN $M --ids $IDS --out $K --mode ctx --ring 2 --ctx 65536 --tag full65 > $K/ctx65k.log 2>&1
echo "EXIT $? $(date -Is) gpu $($Q)"
grep -E "^CTX|STOPPED|EXCEPTION|DIFFERENT|NaN/Inf|MUSE_KV_RING_CHECK|FAILED|one sequence|muse kv check|fork at|KV ring" $K/ctx65k.log | cut -c1-1900 | head -40
echo "end $(date -Is) gpu $($Q)"
