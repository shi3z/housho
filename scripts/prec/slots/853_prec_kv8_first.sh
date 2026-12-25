#!/bin/bash
# Precision study, stage 3: first run of K/V rows as float16 + int8 residual (HOUSHO_MUSE_KV_LO8: 1.5 times the
# bytes of a float16 row; two layers share one extra plane; scales per position and head in the index plane).
# 2,675-token prompt: default bits of this binary; the int8 product arm of slot 850 unchanged; all layers LO8 with
# joined float16 split (the K/V format is then the only difference to the high-precision arm), ring off = ring on,
# prefill = one token per step; the candidate "c3": int8 low-term products + LO8 K/V in layers 0..27 (and 0..23),
# its prefill = decode. Then speed of c3 against the default (first and last): decode 1 / 8 / 32 / 64 rows at a
# 2,048 prefix and one 1,024-row chunk. <= 14 min (late runs are skipped). DRY=1: environment and arguments only.
set -u
export OMP_NUM_THREADS=8
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
X=/home/shi3z/git/housho-ext/muse-study
P=$X/ref/prec
IDS=$X/ref/long2675.hf_ids.txt
BIN=$P/bin/muse_diag_dump.p11
FG=$P/bin/muse_attn_forkgrid.p11
O=$P/speed8
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,clocks_throttle_reasons.active,power.draw,memory.used --format=csv,noheader"
[ -x $BIN ] && [ -x $FG ] && [ -r $M ] && [ -r $IDS ] && [ -r $P/dump/fast/hash.u64 ] && [ -r $P/runs/long2675/lo8_all/hash.u64 ] || { echo "missing file"; exit 3; }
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
run 45 long2675/D_p11 ""
same $R/D_p11/hash.u64 $P/dump/fast/hash.u64 "default, this binary vs the muse-spa default dump"
run 55 long2675/lo8_all_p11 "" $L HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_KV_LO=all
same $R/lo8_all_p11/hash.u64 $R/lo8_all/hash.u64 "int8 low-term products + two K/V planes, this binary vs slot 850"
run 55 long2675/kv8_all "--dump --layers 51" $J HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_KV_LO8=all
run 55 long2675/kv8_all_ring0 "" $J HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_KV_LO8=all HOUSHO_MUSE_KV_RING=0
same $R/kv8_all_ring0/hash.u64 $R/kv8_all/hash.u64 "float16 + int8 K/V, ring off vs ring on"
run 55 long2675/c3_28 "--dump --layers 51" $L HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO8=0-27
run 55 long2675/c3_24 "--dump --layers 51" $L HOUSHO_MUSE_TC_SPLIT=all@0-23,head HOUSHO_MUSE_KV_LO8=0-23
run 110 long2675/c3_28_tbt "--tbt 2049" $L HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO8=0-27
same $R/c3_28_tbt/hash.u64 $R/c3_28/hash.u64 "c3 at depth 28: second process, same arm"
arm default_a HOUSHO_MUSE_ATTN=fast
arm c3_28 $L HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO8=0-27
arm c3_24 $L HOUSHO_MUSE_TC_SPLIT=all@0-23,head HOUSHO_MUSE_KV_LO8=0-23
arm j3_28 $J HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO8=0-27
arm default_b HOUSHO_MUSE_ATTN=fast
[ -n "${DRY:-}" ] || echo "end $(date -Is) gpu $($Q)"
