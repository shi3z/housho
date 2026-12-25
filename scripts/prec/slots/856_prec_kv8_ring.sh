#!/bin/bash
# Precision study, stage 3: the residual planes of the GLOBAL layers stored in the ring of the sliding layers
# (HOUSHO_MUSE_KV_LO8_RECENT=2048 = the sliding window: a global layer uses the int8 K/V residual of position s for
# the row of position p only if p - s < 2,048, so the residuals older than the window need not exist).
# 2,675-token prompt, depth 28, joined float16 split products ("j3r") and int8 products ("c3r"):
#   ring-stored (two pools) = study form with every residual stored and the ring on (HOUSHO_MUSE_KV_LO8_RECENT_FULL=1)
#   = ring off (one pool) = the study form of binary p12 (slots 854 / 855); prefill = one token per step;
# 8,700-token prompt (the ring has turned over 3 times): ring-stored = the p12 study form.
# Then speed of j3r_28 ring-stored against the default: decode 1 / 8 / 32 / 64 rows at a 2,048 prefix, a 1,024-row chunk.
# <= 14 min (late runs are skipped). DRY=1: environment and arguments only.
set -u
export OMP_NUM_THREADS=8
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
X=/home/shi3z/git/housho-ext/muse-study
P=$X/ref/prec
IDS=$X/ref/long2675.hf_ids.txt
BIN=$P/bin/muse_diag_dump.p13
FG=$P/bin/muse_attn_forkgrid.p13
O=$P/speed9
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,clocks_throttle_reasons.active,power.draw,memory.used --format=csv,noheader"
[ -x $BIN ] && [ -x $FG ] && [ -r $M ] && [ -r $IDS ] && [ -r $P/dump/fast/hash.u64 ] && [ -r $P/prompts/doc8700.ids.txt ] || { echo "missing file"; exit 3; }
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
A28="HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO8=0-27 HOUSHO_MUSE_KV_LO8_RECENT=2048"
run 45 long2675/D_p13 ""
same $R/D_p13/hash.u64 $P/dump/fast/hash.u64 "default, this binary vs the muse-spa default dump"
run 55 long2675/j3r_28_ringst "" $J $A28
run 55 long2675/j3r_28_full "" $J $A28 HOUSHO_MUSE_KV_LO8_RECENT_FULL=1
run 55 long2675/j3r_28_ring0 "" $J $A28 HOUSHO_MUSE_KV_RING=0
same $R/j3r_28_ringst/hash.u64 $R/j3r_28_full/hash.u64 "j3r_28: residuals of the global layers in the ring pool vs every residual stored (ring on)"
same $R/j3r_28_ringst/hash.u64 $R/j3r_28_ring0/hash.u64 "j3r_28: ring-stored vs ring off"
same $R/j3r_28_ringst/hash.u64 $R/j3r_28/hash.u64 "j3r_28: ring-stored (this binary) vs the study form of binary p12 (slot 855)"
run 110 long2675/j3r_28_tbt "--tbt 2049" $J $A28
same $R/j3r_28_tbt/hash.u64 $R/j3r_28_ringst/hash.u64 "j3r_28 ring-stored: second process, same arm"
run 55 long2675/c3r_28_ringst "" $L $A28
same $R/c3r_28_ringst/hash.u64 $R/c3r_28/hash.u64 "c3r_28: ring-stored (this binary) vs the study form of binary p12 (slot 854)"
IDS=$P/prompts/doc8700.ids.txt
run 100 doc8700/j3r_28_ringst "" $J $A28
same $P/runs/doc8700/j3r_28_ringst/hash.u64 $P/runs/doc8700/j3r_28/hash.u64 "doc8700 j3r_28: ring-stored (this binary) vs the study form of binary p12 (slot 855)"
IDS=$X/ref/long2675.hf_ids.txt
arm default_a HOUSHO_MUSE_ATTN=fast
arm j3r_28 $J $A28
arm c3r_28 $L $A28
arm default_b HOUSHO_MUSE_ATTN=fast
[ -n "${DRY:-}" ] || echo "end $(date -Is) gpu $($Q)"
