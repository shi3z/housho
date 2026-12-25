#!/bin/bash
# Precision study, stage 2: K/V as two float16 planes (HOUSHO_MUSE_KV_LO, default off). (1) default bits of the new
# binary against the muse-spa default dump; (2) KV_LO=all + split activations, serial form: bits against the
# float32-row arm (HOUSHO_MUSE_KV_F32=1 HOUSHO_MUSE_ATTN=tc) of slot 810; (3) the automatic (parallel) form and
# (4) the ring off: bits against (2); (5) layers 0..39 only (K/V and split): final residual. 2,675-token prompt.
# Not a timing. <= 6 min. DRY=1: files and environment only.
set -u
export OMP_NUM_THREADS=8
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
X=/home/shi3z/git/housho-ext/muse-study
P=$X/ref/prec
IDS=$X/ref/long2675.hf_ids.txt
BIN=$P/bin/muse_diag_dump.p4
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,clocks_throttle_reasons.active,memory.used --format=csv,noheader"
[ -x $BIN ] && [ -r $M ] && [ -r $IDS ] && [ -r $P/dump/fast/hash.u64 ] && [ -r $P/runs/long2675/split_all_tc32/hash.u64 ] || { echo "missing file"; exit 3; }
run() { # seconds, output name, tool arguments (quoted), environment...
    local t=$1 n=$2 extra=$3; shift 3
    mkdir -p $P/runs/$n || exit 3
    if [ -n "${DRY:-}" ]; then echo "dry: $n timeout $t extra '$extra' env $*"; env "$@" true || echo "BAD ENV"; return; fi
    echo "==== RUN $n: $* $extra"
    env "$@" nice -n 10 timeout $t $BIN $M $IDS $P/runs/$n $extra 2>&1 | tee $P/runs/$n.log | grep -E "muse-glimmer: HOUSHO|KV ring|positions,|DONE|rror" | tail -5 | cut -c1-300
    echo "EXIT $n ${PIPESTATUS[0]}"
}
same() { [ -n "${DRY:-}" ] && return; if cmp -s $1 $2; then echo "BITS EQUAL: $3"; else echo "BITS DIFFER: $3"; fi; }
[ -n "${DRY:-}" ] || { echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN; }
R=$P/runs/long2675
run 50 long2675/D_p4 ""
same $R/D_p4/hash.u64 $P/dump/fast/hash.u64 "default, new binary vs the muse-spa default dump (all logits of all positions)"
run 60 long2675/lo_all_serial "--dump --layers 51" HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_KV_LO=all HOUSHO_MUSE_KV_LO_FORM=serial HOUSHO_MUSE_KV_VERBOSE=1
same $R/lo_all_serial/hash.u64 $R/split_all_tc32/hash.u64 "two float16 planes (ring on) vs float32 rows, both with split activations"
run 60 long2675/lo_all "" HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_KV_LO=all
same $R/lo_all/hash.u64 $R/lo_all_serial/hash.u64 "automatic form vs serial form"
run 60 long2675/lo_all_ring0 "" HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_KV_LO=all HOUSHO_MUSE_KV_RING=0
same $R/lo_all_ring0/hash.u64 $R/lo_all/hash.u64 "ring off vs ring on"
run 60 long2675/lo_0-39 "--dump --layers 51" HOUSHO_MUSE_TC_SPLIT=all@0-39,head HOUSHO_MUSE_KV_LO=0-39
[ -n "${DRY:-}" ] || echo "end $(date -Is) gpu $($Q)"
