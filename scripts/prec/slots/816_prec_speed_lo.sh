#!/bin/bash
# Precision study, stage 2: speed of the two-plane K/V arm (HOUSHO_MUSE_KV_LO, ring on, parallel Tensor-Core
# attention) with split activations in two launches and in the joined form, all layers and layers 0..39, against the
# default (first and last arm): whole decode step of 1 / 8 / 32 / 64 forked rows at a 2,048 prefix (32 steps per
# cell) and one 1,024-row chunk at 2,048. One process per arm; cells start at <= 68 C if the bounded wait reaches it
# (temperature printed per cell). <= 11 min. DRY=1: arguments only.
set -u
export OMP_NUM_THREADS=8
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
X=/home/shi3z/git/housho-ext/muse-study
P=$X/ref/prec
IDS=$X/ref/long2675.hf_ids.txt
BIN=$P/bin/muse_attn_forkgrid.p7
O=$P/speed3
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,clocks_throttle_reasons.active,power.draw,memory.used --format=csv,noheader"
mkdir -p $O || exit 3
[ -x $BIN ] && [ -r $M ] && [ -r $IDS ] || { echo "missing file"; exit 3; }
DEC="--mode forkdec --prefix 2048 --private 0 --seqs 1,8,32,64 --kv-gib 8 --steps 32 --cool-max 12"
PRE="--mode prefill --at 2048 --chunks 1024 --kv-gib 8 --cool-max 12"
LO="HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_KV_LO=all"
LO39="HOUSHO_MUSE_TC_SPLIT=all@0-39,head HOUSHO_MUSE_KV_LO=0-39"
J="HOUSHO_MUSE_TC_SPLIT_FORM=joined"
run() { # seconds, tag, mode arguments (quoted), environment...
    local t=$1 tag=$2 args=$3; shift 3
    if [ -n "${DRY:-}" ]; then env "$@" $BIN $M $IDS $args --dry-run | tail -1; echo "dry: $tag timeout $t env $*"; return; fi
    echo "==== ARM $tag: $* | before: $($Q) | load $(cut -d' ' -f1 /proc/loadavg)"
    env "$@" nice -n 5 timeout $t $BIN $M $IDS $args 2>&1 | tee $O/$tag.log | grep -E "^FORKDEC|^PREFILL|DONE|rror" | cut -c1-420
    echo "EXIT $tag ${PIPESTATUS[0]} | after: $($Q)"
}
[ -n "${DRY:-}" ] || { echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN; }
run 70 dec_default_a "$DEC" HOUSHO_MUSE_ATTN=fast
run 75 dec_lo_two "$DEC" $LO
run 75 dec_lo_join "$DEC" $LO $J
run 75 dec_lo39_join "$DEC" $LO39 $J
run 70 dec_default_b "$DEC" HOUSHO_MUSE_ATTN=fast
run 55 pre_default "$PRE" HOUSHO_MUSE_ATTN=fast
run 60 pre_lo_two "$PRE" $LO
run 60 pre_lo_join "$PRE" $LO $J
run 60 pre_lo39_join "$PRE" $LO39 $J
[ -n "${DRY:-}" ] || echo "end $(date -Is) gpu $($Q)"
