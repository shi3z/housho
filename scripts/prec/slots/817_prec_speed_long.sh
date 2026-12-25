#!/bin/bash
# Precision study, stage 2: speed at long prefixes, default against the two-plane K/V arm with joined split products
# (the float32-grade arm in its ring-capable form): whole decode step of 1 / 8 / 32 / 64 forked rows at 8,192 and
# 32,768 positions (16 steps per cell) and one 1,024-row chunk at 8,192 and at 32,768. One process per cell group;
# temperature printed per cell. <= 13 min. DRY=1: arguments only.
set -u
export OMP_NUM_THREADS=8
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
X=/home/shi3z/git/housho-ext/muse-study
P=$X/ref/prec
IDS=$X/ref/long2675.hf_ids.txt
BIN=$P/bin/muse_attn_forkgrid.p8
O=$P/speed4
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,clocks_throttle_reasons.active,power.draw,memory.used --format=csv,noheader"
mkdir -p $O || exit 3
[ -x $BIN ] && [ -x $P/bin/tf32_probe ] && [ -r $M ] && [ -r $IDS ] || { echo "missing file"; exit 3; }
D8="--mode forkdec --prefix 8192 --private 0 --seqs 1,8,32,64 --kv-gib 10 --steps 16 --cool-max 8"
D32="--mode forkdec --prefix 32768 --private 0 --seqs 1,8,32,64 --kv-gib 10 --steps 16 --cool-max 8"
PRE="--mode prefill --at 8192,32768 --chunks 1024 --kv-gib 10 --cool-max 8"
LO="HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_KV_LO=all HOUSHO_MUSE_TC_SPLIT_FORM=joined"
run() { # seconds, tag, mode arguments (quoted), environment...
    local t=$1 tag=$2 args=$3; shift 3
    if [ -n "${DRY:-}" ]; then env "$@" $BIN $M $IDS $args --dry-run | tail -1; echo "dry: $tag timeout $t env $*"; return; fi
    echo "==== ARM $tag: $* | before: $($Q) | load $(cut -d' ' -f1 /proc/loadavg)"
    env "$@" nice -n 5 timeout $t $BIN $M $IDS $args 2>&1 | tee $O/$tag.log | grep -E "^FORKDEC|^PREFILL|DONE|rror" | cut -c1-420
    echo "EXIT $tag ${PIPESTATUS[0]} | after: $($Q)"
}
[ -n "${DRY:-}" ] || { echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN; }
[ -n "${DRY:-}" ] || { echo "==== TF32 probe (what a tf32 Tensor-Core product keeps of its inputs)"; timeout 20 $P/bin/tf32_probe; echo "EXIT tf32 $?"; }
run 70 d8_default "$D8" HOUSHO_MUSE_ATTN=fast
run 90 d8_lo "$D8" $LO
run 120 d32_default "$D32" HOUSHO_MUSE_ATTN=fast
run 170 d32_lo "$D32" $LO
run 120 pre_default "$PRE" HOUSHO_MUSE_ATTN=fast
run 180 pre_lo "$PRE" $LO
[ -n "${DRY:-}" ] || echo "end $(date -Is) gpu $($Q)"
