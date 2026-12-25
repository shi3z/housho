#!/bin/bash
# Precision study, stage 3: first run of the int8 low-term product (HOUSHO_MUSE_TC_SPLIT_FORM=lo8: the low part of a
# split product as one m16n8k32 integer instruction per 32 columns inside the launch of the float16 term).
# 2,675-token prompt: default bits of this binary; joined form unchanged; lo8 with two K/V planes at full depth and
# at depth 28 (final residual dumped: accuracy is computed on the CPU afterwards); prefill (large tiling) = one token
# per step (block-term tiling) from position 2,049; a second process. Then speed against the default (first and
# last) and the joined form: whole decode step of 1 / 8 / 32 / 64 rows at a 2,048 prefix and one 1,024-row chunk.
# <= 14 min (runs that would start after 12.5 min are skipped). DRY=1: environment and arguments only.
set -u
export OMP_NUM_THREADS=8
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
X=/home/shi3z/git/housho-ext/muse-study
P=$X/ref/prec
IDS=$X/ref/long2675.hf_ids.txt
BIN=$P/bin/muse_diag_dump.p10
FG=$P/bin/muse_attn_forkgrid.p10
O=$P/speed7
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,clocks_throttle_reasons.active,power.draw,memory.used --format=csv,noheader"
[ -x $BIN ] && [ -x $FG ] && [ -r $M ] && [ -r $IDS ] && [ -r $P/dump/fast/hash.u64 ] && [ -r $P/runs/long2675/lo_all/hash.u64 ] || { echo "missing file"; exit 3; }
mkdir -p $O || exit 3
J=HOUSHO_MUSE_TC_SPLIT_FORM=joined
L=HOUSHO_MUSE_TC_SPLIT_FORM=lo8
T0=$(date +%s)
late() { [ $(( $(date +%s) - T0 )) -gt 750 ]; }
run() { # seconds, output name, tool arguments (quoted), environment...
    local t=$1 n=$2 extra=$3; shift 3
    if [ -n "${DRY:-}" ]; then echo "dry: $n timeout $t extra '$extra' env $*"; env "$@" true || echo "BAD ENV"; return; fi
    if late; then echo "SKIPPED $n (time)"; return; fi
    mkdir -p $P/runs/$n || exit 3
    echo "==== RUN $n: $* $extra"
    env "$@" nice -n 10 timeout $t $BIN $M $IDS $P/runs/$n $extra 2>&1 | tee $P/runs/$n.log | grep -E "muse-glimmer: HOUSHO|PREFILL|first difference|DONE|rror|what" | tail -5 | cut -c1-300
    echo "EXIT $n ${PIPESTATUS[0]}"
}
same() { [ -n "${DRY:-}" ] && return; if cmp -s $1 $2; then echo "BITS EQUAL: $3"; else echo "BITS DIFFER: $3"; fi; }
DEC="--mode forkdec --prefix 2048 --private 0 --seqs 1,8,32,64 --kv-gib 8 --steps 24 --cool-max 4"
PRE="--mode prefill --at 2048 --chunks 1024 --kv-gib 8 --cool-max 4"
sp() { # seconds, tag, mode arguments (quoted), environment...
    local t=$1 tag=$2 args=$3; shift 3
    if [ -n "${DRY:-}" ]; then env "$@" $FG $M $IDS $args --dry-run | tail -1; echo "dry: $tag timeout $t env $*"; return; fi
    if late; then echo "SKIPPED $tag (time)"; return; fi
    echo "==== ARM $tag: $* | before: $($Q) | load $(cut -d' ' -f1 /proc/loadavg)"
    env "$@" nice -n 5 timeout $t $FG $M $IDS $args 2>&1 | tee $O/$tag.log | grep -E "^FORKDEC|^PREFILL|rror|what" | cut -c1-330
    echo "EXIT $tag ${PIPESTATUS[0]} | after: $($Q)"
}
arm() { local n=$1; shift; sp 50 dec_$n "$DEC" "$@"; sp 40 pre_$n "$PRE" "$@"; }
[ -n "${DRY:-}" ] || { echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN $FG; }
R=$P/runs/long2675
run 45 long2675/D_p10 ""
same $R/D_p10/hash.u64 $P/dump/fast/hash.u64 "default, this binary vs the muse-spa default dump"
run 55 long2675/join_p10 "" $J HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_KV_LO=all
same $R/join_p10/hash.u64 $R/lo_all/hash.u64 "joined form, this binary vs slot 813"
run 55 long2675/lo8_all "--dump --layers 51" $L HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_KV_LO=all
run 55 long2675/d_lo8_28 "--dump --layers 51" $L HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO=0-27
run 110 long2675/lo8_tbt "--tbt 2049" $L HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_KV_LO=all
same $R/lo8_tbt/hash.u64 $R/lo8_all/hash.u64 "int8 low term: second process, same arm"
same $R/lo8_all/hash.u64 $R/lo_all/hash.u64 "int8 low term vs two float16 terms (expected to DIFFER: another arithmetic)"
arm default_a HOUSHO_MUSE_ATTN=fast
arm lo8_28 $L HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO=0-27
arm lo28 $J HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO=0-27
arm lo8_24 $L HOUSHO_MUSE_TC_SPLIT=all@0-23,head HOUSHO_MUSE_KV_LO=0-23
arm lo8_all $L HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_KV_LO=all
arm default_b HOUSHO_MUSE_ATTN=fast
[ -n "${DRY:-}" ] || echo "end $(date -Is) gpu $($Q)"
