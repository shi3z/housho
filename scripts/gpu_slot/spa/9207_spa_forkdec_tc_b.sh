#!/bin/bash
# Whole-model decode of forked agents over a shared prefix with private contexts (owner's grid: prefix x private x
# 8/32/64 forks), attention kernel tc (experimental kernel that fails the long-prompt limits).
# Cells beyond --budget private positions are pruned for slot time (printed). Not cold: the GPU is not cooled between
# cells (10 s at most); temperature and clock are on every line. ~25 GiB, < 15 min. DRY=1: arguments and files only.
set -u
export OMP_NUM_THREADS=8
S=/tmp/claude-1000/s/361883821474/scratchpad
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
IDS=/home/shi3z/git/housho-ext/muse-study/ref/long2675.hf_ids.txt
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,clocks_throttle_reasons.active,memory.used --format=csv,noheader"
BIN=$S/spa/bin/muse_attn_forkgrid.v10
mkdir -p $S/spa/forkdec
[ -x $BIN ] && [ -r $M ] && [ -r $IDS ] || { echo "missing file"; exit 3; }
ARGS="--prefix 16384,32768 --private 512,2048,8192 --seqs 8,32,64 --budget 140000 --kv-gib 40 --steps 8"
if [ -n "${DRY:-}" ]; then $BIN $M $IDS $ARGS --dry-run; echo "dry run EXIT $?"; exit 0; fi
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN
HOUSHO_MUSE_ATTN=tc nice -n 10 timeout 840 $BIN $M $IDS $ARGS 2>&1 | tee $S/spa/forkdec/tc_b.log
echo "EXIT ${PIPESTATUS[0]}"
echo "end $(date -Is) gpu $($Q)"
