#!/bin/bash
# Muse Glimmer, branch muse-spa, whole-model prefill by position (tests/muse_grid.cpp), attention fast: 2,048 new
# positions in chunks of 256 / 1,024 rows on top of 0 / 2,048 / 8,192 / 16,384 / 32,768 positions; every cell waits for
# <= 68 C. ~20 GiB, < 14 min.
set -u
export OMP_NUM_THREADS=8
S=/tmp/claude-1000/s/361883821474/scratchpad
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
R=/home/shi3z/git/housho-ext/muse-study/ref
IDS=$R/long2675.hf_ids.txt
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,clocks_throttle_reasons.active,memory.used --format=csv,noheader"
cool() { for i in $(seq 1 12); do t=$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader); [ "$t" -le 68 ] && break; sleep 10; done; echo "after waiting: $(date -Is) gpu $($Q)"; }
BIN=$S/spa/bin/muse_grid.v10
mkdir -p $S/spa/grid; [ -x $BIN ] && [ -r $M ] && [ -r $IDS ] || { echo "missing file"; exit 3; }; [ -n "${DRY:-}" ] && { echo "dry run ok"; exit 0; }
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN
cool
HOUSHO_MUSE_ATTN=fast nice -n 10 timeout 720 $BIN $M $IDS --mode prefill --kv-gib 6 --chunks 256,1024 --at 0,2048,8192,16384,32768 2>&1 | tee $S/spa/grid/prefill_fast.log
echo "EXIT ${PIPESTATUS[0]}"
echo "end $(date -Is) gpu $($Q)"
