#!/bin/bash
# Precision study, stage 3: sustained decode speed of the third configuration "j3_28" (joined float16 split products
# and K/V as float16 + int8 residual in layers 0..27) against the default at steady temperature: 32 sequences decode
# without pause for 90 s, in the order j3_28, default, j3_28, default (the first run also warms the card; the
# later runs start hot). tok/s per 30 s window with temperature and clock. <= 9 min. DRY=1: arguments only.
set -u
export OMP_NUM_THREADS=8
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
X=/home/shi3z/git/housho-ext/muse-study
P=$X/ref/prec
IDS=$X/ref/long2675.hf_ids.txt
BIN=$P/bin/muse_attn_forkgrid.p15
O=$P/speed10
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,clocks_throttle_reasons.active,power.draw,memory.used --format=csv,noheader"
mkdir -p $O || exit 3
[ -x $BIN ] && [ -r $M ] && [ -r $IDS ] || { echo "missing file"; exit 3; }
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
sus() { # name, environment...
    local n=$1; shift
    if [ -n "${DRY:-}" ]; then env "$@" $BIN $M $IDS $SUS --dry-run | tail -1; echo "dry: sus_$n env $*"; return; fi
    if [ $(( $(date +%s) - T0 )) -gt 700 ]; then echo "SKIPPED sus_$n (time)"; return; fi
    echo "==== SUSTAIN $n: $* | before: $($Q)"
    env "$@" nice -n 5 timeout 130 $BIN $M $IDS $SUS 2>&1 | tee $O/sus_$n.log | grep -E "^SUSTAIN|rror" | cut -c1-200
    echo "EXIT sus_$n ${PIPESTATUS[0]} | after: $($Q)"
}
SUS="--mode sustain --seqs 32 --seconds 90 --kv-gib 14 --cool-max 1"
C3="$J HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO8=0-27"
sus j3_28_a $C3
sus default_a HOUSHO_MUSE_ATTN=fast
sus j3_28_b $C3
sus default_b HOUSHO_MUSE_ATTN=fast
[ -n "${DRY:-}" ] || echo "end $(date -Is) gpu $($Q)"
