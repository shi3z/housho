#!/bin/bash
# Precision study, stage 2: cost separation on the 2,675-token prompt, every component raised ALONE from the default
# and in pairs: attention arithmetic (Tensor-Core kernel, float16 K/V), K low term only, V low term only, K + V,
# linears (split activations) + K, linears + V; and the joined form of the split products (bits against the
# two-launch form of slot 813). Final residual of every arm dumped. Not a timing. <= 8 min. DRY=1: environment only.
set -u
export OMP_NUM_THREADS=8
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
X=/home/shi3z/git/housho-ext/muse-study
P=$X/ref/prec
IDS=$X/ref/long2675.hf_ids.txt
BIN=$P/bin/muse_diag_dump.p7
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,clocks_throttle_reasons.active,memory.used --format=csv,noheader"
[ -x $BIN ] && [ -r $M ] && [ -r $IDS ] && [ -r $P/runs/long2675/lo_all/hash.u64 ] || { echo "missing file"; exit 3; }
run() { # seconds, output name, environment...
    local t=$1 n=$2; shift 2
    mkdir -p $P/runs/$n || exit 3
    if [ -n "${DRY:-}" ]; then echo "dry: $n timeout $t env $*"; env "$@" true || echo "BAD ENV"; return; fi
    echo "==== RUN $n: $*"
    env "$@" nice -n 10 timeout $t $BIN $M $IDS $P/runs/$n --dump --layers 51 2>&1 | tee $P/runs/$n.log | grep -E "muse-glimmer: HOUSHO|positions,|DONE|rror" | tail -4 | cut -c1-260
    echo "EXIT $n ${PIPESTATUS[0]}"
}
same() { [ -n "${DRY:-}" ] && return; if cmp -s $1 $2; then echo "BITS EQUAL: $3"; else echo "BITS DIFFER: $3"; fi; }
[ -n "${DRY:-}" ] || { echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN; }
R=long2675
run 55 $R/join_all HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_KV_LO=all HOUSHO_MUSE_TC_SPLIT_FORM=joined
same $P/runs/$R/join_all/hash.u64 $P/runs/$R/lo_all/hash.u64 "joined form vs two launches (split all + two-plane K/V)"
run 50 $R/sep_attn_tc HOUSHO_MUSE_ATTN=tc
run 55 $R/sep_k HOUSHO_MUSE_KV_LO=all HOUSHO_MUSE_KV_LO_TERMS=k
run 55 $R/sep_v HOUSHO_MUSE_KV_LO=all HOUSHO_MUSE_KV_LO_TERMS=v
run 55 $R/sep_kv HOUSHO_MUSE_KV_LO=all
run 55 $R/sep_lin HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_TC_SPLIT_FORM=joined
run 55 $R/sep_lin_k HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_KV_LO=all HOUSHO_MUSE_KV_LO_TERMS=k
run 55 $R/sep_lin_v HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_KV_LO=all HOUSHO_MUSE_KV_LO_TERMS=v
[ -n "${DRY:-}" ] || echo "end $(date -Is) gpu $($Q)"
