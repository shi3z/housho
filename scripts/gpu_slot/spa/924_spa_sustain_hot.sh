#!/bin/bash
# Muse Glimmer, branch muse-spa, HOT: 64 distinct sequences from 2,048 positions decode without pause for 210 s,
# attention tc, then the same with attention fast (no cooling in between: steady-state temperature). ~30 GiB, < 14 min.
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
for m in tc fast; do
  echo "######## attention $m, gpu $($Q)"
  HOUSHO_MUSE_ATTN=$m nice -n 10 timeout 380 $BIN $M $IDS --mode sustain --kind distinct --seqs 64 --kv-gib 30 --seconds 210 2>&1 | tee $S/spa/grid/sustain_$m.log
  echo "EXIT ${PIPESTATUS[0]}"
done
echo "end $(date -Is) gpu $($Q)"
