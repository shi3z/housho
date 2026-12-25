#!/bin/bash
# Precision study, task 4: speed cost of the float32-grade arm, repeat with 32 steps per cell (807/808/810 had 8 and
# a loaded host): whole decode step of 1 / 8 / 32 / 64 forked rows at a 2,048 prefix and one 1,024-row chunk at
# 2,048 for the default (first and last arm), split activations alone, and split activations (all layers / layers
# 0..39) + float32 K/V rows + the Tensor-Core attention in its float32-row form. Then prefill-vs-decode bit identity
# of the float32-grade arm on the 615-token generation prompt. One process per arm, cells started at <= 68 C
# (bounded wait in the tool). <= 12 min. DRY=1: arguments only.
set -u
export OMP_NUM_THREADS=8
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
X=/home/shi3z/git/housho-ext/muse-study
P=$X/ref/prec
IDS=$X/ref/long2675.hf_ids.txt
BIN=$P/bin/muse_attn_forkgrid.p3
DBIN=$P/bin/muse_diag_dump.p3
O=$P/speed2
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,clocks_throttle_reasons.active,power.draw,memory.used --format=csv,noheader"
mkdir -p $O $P/runs/gen615/fix_tbt || exit 3
[ -x $BIN ] && [ -x $DBIN ] && [ -r $M ] && [ -r $IDS ] && [ -r $P/prompts/gen615.ids.txt ] || { echo "missing file"; exit 3; }
DEC="--mode forkdec --prefix 2048 --private 0 --seqs 1,8,32,64 --kv-gib 6 --steps 32 --cool-max 12"
PRE="--mode prefill --at 2048 --chunks 1024 --kv-gib 6 --cool-max 12"
TC32="HOUSHO_MUSE_KV_F32=1 HOUSHO_MUSE_ATTN=tc"
run() { # seconds, tag, mode arguments (quoted), environment...
    local t=$1 tag=$2 args=$3; shift 3
    if [ -n "${DRY:-}" ]; then env "$@" $BIN $M $IDS $args --dry-run | tail -1; echo "dry: $tag timeout $t env $*"; return; fi
    echo "==== ARM $tag: $* | before: $($Q) | load $(cut -d' ' -f1 /proc/loadavg)"
    env "$@" nice -n 5 timeout $t $BIN $M $IDS $args 2>&1 | tee $O/$tag.log | grep -E "^FORKDEC|^PREFILL|DONE|rror" | cut -c1-420
    echo "EXIT $tag ${PIPESTATUS[0]} | after: $($Q)"
}
[ -n "${DRY:-}" ] || { echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN $DBIN; }
run 70 dec_default_a "$DEC" HOUSHO_MUSE_ATTN=fast
run 70 dec_split "$DEC" HOUSHO_MUSE_ATTN=fast HOUSHO_MUSE_TC_SPLIT=all
run 75 dec_fix_all "$DEC" HOUSHO_MUSE_TC_SPLIT=all $TC32
run 75 dec_fix_0-39 "$DEC" HOUSHO_MUSE_TC_SPLIT=all@0-39,head $TC32
run 70 dec_default_b "$DEC" HOUSHO_MUSE_ATTN=fast
run 60 pre_default "$PRE" HOUSHO_MUSE_ATTN=fast
run 60 pre_fix_all "$PRE" HOUSHO_MUSE_TC_SPLIT=all $TC32
run 60 pre_fix_0-39 "$PRE" HOUSHO_MUSE_TC_SPLIT=all@0-39,head $TC32
if [ -n "${DRY:-}" ]; then echo "dry: tbt"; else
    echo "==== prefill vs decode, float32-grade arm"
    env HOUSHO_MUSE_TC_SPLIT=all $TC32 nice -n 5 timeout 90 $DBIN $M $P/prompts/gen615.ids.txt $P/runs/gen615/fix_tbt --tbt 215 2>&1 | tee $P/runs/gen615/fix_tbt.log | grep -E "PREFILL|first difference|DONE|rror" | cut -c1-300
    echo "EXIT fix_tbt ${PIPESTATUS[0]}"
    echo "end $(date -Is) gpu $($Q)"
fi
