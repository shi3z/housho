#!/bin/bash
# Precision study, stage 2: speed of the mixed candidates against the default (first and last arm): split products
# (joined) in the first 20 / 24 / 32 layers, K/V as two float16 planes in the SLIDING layers of that range and as
# int16 + scale everywhere else (mix), or two planes in all layers of the range (lo32). Whole decode step of 1 / 8 / 32 / 64 forked rows at a 2,048 prefix (24 steps per cell)
# and one 1,024-row chunk at 2,048; one process per arm and mode, temperature printed per cell. Then 90 s of
# sustained decode of 32 sequences without pause (default, mix24, the full high-precision arm): tok/s per 30 s
# window with temperature and clock. <= 14.5 min (arms that would start late are skipped). DRY=1: arguments only.
set -u
export OMP_NUM_THREADS=8
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
X=/home/shi3z/git/housho-ext/muse-study
P=$X/ref/prec
IDS=$X/ref/long2675.hf_ids.txt
BIN=$P/bin/muse_attn_forkgrid.p9
O=$P/speed6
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
arm default_a HOUSHO_MUSE_ATTN=fast
arm mix24 $J HOUSHO_MUSE_TC_SPLIT=all@0-23,head HOUSHO_MUSE_KV_LO=0+1+2+4+5+6+8+9+10+12+13+14+16+17+18+20+21+22 HOUSHO_MUSE_KV_I16=3+7+11+15+19+23+24-51
arm mix32 $J HOUSHO_MUSE_TC_SPLIT=all@0-31,head HOUSHO_MUSE_KV_LO=0+1+2+4+5+6+8+9+10+12+13+14+16+17+18+20+21+22+24+25+26+28+29+30 HOUSHO_MUSE_KV_I16=3+7+11+15+19+23+27+31+32-51
arm mix20 $J HOUSHO_MUSE_TC_SPLIT=all@0-19,head HOUSHO_MUSE_KV_LO=0+1+2+4+5+6+8+9+10+12+13+14+16+17+18 HOUSHO_MUSE_KV_I16=3+7+11+15+19+20-51
arm lo32 $J HOUSHO_MUSE_TC_SPLIT=all@0-31,head HOUSHO_MUSE_KV_LO=0-31
arm default_b HOUSHO_MUSE_ATTN=fast
sus() { # name, environment...
    local n=$1; shift
    if [ -n "${DRY:-}" ]; then env "$@" $BIN $M $IDS $SUS --dry-run | tail -1; echo "dry: sus_$n env $*"; return; fi
    if [ $(( $(date +%s) - T0 )) -gt 700 ]; then echo "SKIPPED sus_$n (time)"; return; fi
    echo "==== SUSTAIN $n: $* | before: $($Q)"
    env "$@" nice -n 5 timeout 130 $BIN $M $IDS $SUS 2>&1 | tee $O/sus_$n.log | grep -E "^SUSTAIN|rror" | cut -c1-200
    echo "EXIT sus_$n ${PIPESTATUS[0]} | after: $($Q)"
}
SUS="--mode sustain --seqs 32 --seconds 90 --kv-gib 14 --cool-max 1"
sus default HOUSHO_MUSE_ATTN=fast
sus mix24 $J HOUSHO_MUSE_TC_SPLIT=all@0-23,head HOUSHO_MUSE_KV_LO=0+1+2+4+5+6+8+9+10+12+13+14+16+17+18+20+21+22 HOUSHO_MUSE_KV_I16=3+7+11+15+19+23+24-51
sus fix $J HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_KV_LO=all
[ -n "${DRY:-}" ] || echo "end $(date -Is) gpu $($Q)"
