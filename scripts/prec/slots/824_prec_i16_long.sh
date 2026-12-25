#!/bin/bash
# Precision study, stage 2: K/V as 16-bit fixed point (HOUSHO_MUSE_KV_I16: int16 values + a float16 scale per position
# and head; the bytes of the float16 pool + 0.8 %), 2,675-token prompt: with all products split (the K/V format is
# then the only rounding left), alone, with products split in the attention side only; ring off = ring on; prefill =
# token-by-token decode from position 2,049; default bits of this binary. Not a timing. <= 7 min. DRY=1: env only.
set -u
export OMP_NUM_THREADS=8
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
X=/home/shi3z/git/housho-ext/muse-study
P=$X/ref/prec
IDS=$X/ref/long2675.hf_ids.txt
BIN=$P/bin/muse_diag_dump.p9
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,clocks_throttle_reasons.active,memory.used --format=csv,noheader"
[ -x $BIN ] && [ -r $M ] && [ -r $IDS ] && [ -r $P/dump/fast/hash.u64 ] || { echo "missing file"; exit 3; }
J=HOUSHO_MUSE_TC_SPLIT_FORM=joined
run() { # seconds, output name, tool arguments (quoted), environment...
    local t=$1 n=$2 extra=$3; shift 3
    if [ -n "${DRY:-}" ]; then echo "dry: $n timeout $t extra '$extra' env $*"; env "$@" true || echo "BAD ENV"; return; fi
    mkdir -p $P/runs/$n || exit 3
    echo "==== RUN $n: $* $extra"
    env "$@" nice -n 10 timeout $t $BIN $M $IDS $P/runs/$n $extra 2>&1 | tee $P/runs/$n.log | grep -E "muse-glimmer: HOUSHO|PREFILL|first difference|DONE|rror|what" | tail -5 | cut -c1-300
    echo "EXIT $n ${PIPESTATUS[0]}"
}
same() { [ -n "${DRY:-}" ] && return; if cmp -s $1 $2; then echo "BITS EQUAL: $3"; else echo "BITS DIFFER: $3"; fi; }
[ -n "${DRY:-}" ] || { echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN; }
R=$P/runs/long2675
run 45 long2675/D_p9 ""
same $R/D_p9/hash.u64 $P/dump/fast/hash.u64 "default, this binary vs the muse-spa default dump"
run 55 long2675/i16_split "--dump --layers 51" $J HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_KV_I16=all
run 55 long2675/i16_split_ring0 "" $J HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_KV_I16=all HOUSHO_MUSE_KV_RING=0
same $R/i16_split_ring0/hash.u64 $R/i16_split/hash.u64 "int16 K/V, ring off vs ring on"
run 55 long2675/i16_only "--dump --layers 51" HOUSHO_MUSE_KV_I16=all
run 55 long2675/i16_attn "--dump --layers 51" $J HOUSHO_MUSE_TC_SPLIT=q,k,v,gate,o HOUSHO_MUSE_KV_I16=all
run 55 long2675/i16_0-39 "--dump --layers 51" $J HOUSHO_MUSE_TC_SPLIT=all@0-39,head HOUSHO_MUSE_KV_I16=0-39
run 110 long2675/i16_tbt "--tbt 2049" $J HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_KV_I16=all
same $R/i16_tbt/hash.u64 $R/i16_split/hash.u64 "second process, same arm"
[ -n "${DRY:-}" ] || echo "end $(date -Is) gpu $($Q)"
