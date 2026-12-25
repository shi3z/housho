#!/bin/bash
# Precision study, stage 2: speed of the third-configuration candidates against the default (first and last arm):
# split products (joined) and K/V formats restricted to the first 16 / 20 / 24 layers, K/V as two float16 planes (LO)
# or as int16 + scale (I16). Whole decode step of 1 / 8 / 32 / 64 forked rows at a 2,048 prefix (24 steps per cell)
# and one 1,024-row chunk at 2,048; one process per arm and mode, temperature printed per cell. Then the TF32 input
# precision probe. <= 14 min (arms that would start after 12.5 min are skipped). DRY=1: arguments only.
set -u
export OMP_NUM_THREADS=8
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
X=/home/shi3z/git/housho-ext/muse-study
P=$X/ref/prec
IDS=$X/ref/long2675.hf_ids.txt
BIN=$P/bin/muse_attn_forkgrid.p9
O=$P/speed5
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,clocks_throttle_reasons.active,power.draw,memory.used --format=csv,noheader"
mkdir -p $O || exit 3
[ -x $BIN ] && [ -x $P/bin/tf32_probe ] && [ -r $M ] && [ -r $IDS ] || { echo "missing file"; exit 3; }
DEC="--mode forkdec --prefix 2048 --private 0 --seqs 1,8,32,64 --kv-gib 8 --steps 24 --cool-max 6"
PRE="--mode prefill --at 2048 --chunks 1024 --kv-gib 8 --cool-max 6"
J="HOUSHO_MUSE_TC_SPLIT_FORM=joined"
T0=$(date +%s)
run() { # seconds, tag, mode arguments (quoted), environment...
    local t=$1 tag=$2 args=$3; shift 3
    if [ -n "${DRY:-}" ]; then env "$@" $BIN $M $IDS $args --dry-run | tail -1; echo "dry: $tag timeout $t env $*"; return; fi
    if [ $(( $(date +%s) - T0 )) -gt 750 ]; then echo "SKIPPED $tag (time)"; return; fi
    echo "==== ARM $tag: $* | before: $($Q) | load $(cut -d' ' -f1 /proc/loadavg)"
    env "$@" nice -n 5 timeout $t $BIN $M $IDS $args 2>&1 | tee $O/$tag.log | grep -E "^FORKDEC|^PREFILL|rror" | cut -c1-420
    echo "EXIT $tag ${PIPESTATUS[0]} | after: $($Q)"
}
arm() { # name, environment...
    local n=$1; shift
    run 50 dec_$n "$DEC" "$@"
    run 40 pre_$n "$PRE" "$@"
}
[ -n "${DRY:-}" ] || { echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN; }
arm default_a HOUSHO_MUSE_ATTN=fast
arm lo24 $J HOUSHO_MUSE_TC_SPLIT=all@0-23,head HOUSHO_MUSE_KV_LO=0-23
arm lo20 $J HOUSHO_MUSE_TC_SPLIT=all@0-19,head HOUSHO_MUSE_KV_LO=0-19
arm i16_all $J HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_KV_I16=all
arm i16_sp24 $J HOUSHO_MUSE_TC_SPLIT=all@0-23,head HOUSHO_MUSE_KV_I16=all
arm i16_sp20 $J HOUSHO_MUSE_TC_SPLIT=all@0-19,head HOUSHO_MUSE_KV_I16=all
arm i16_only HOUSHO_MUSE_KV_I16=all
arm lo16 $J HOUSHO_MUSE_TC_SPLIT=all@0-15,head HOUSHO_MUSE_KV_LO=0-15
arm default_b HOUSHO_MUSE_ATTN=fast
[ -n "${DRY:-}" ] || { echo "==== TF32 probe"; timeout 20 $P/bin/tf32_probe; echo "EXIT tf32 $?"; echo "end $(date -Is) gpu $($Q)"; }
