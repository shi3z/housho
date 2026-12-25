#!/bin/bash
# Precision study: (1) the default with the new binary: logit bits against the earlier default dump (the default-off
# switches change nothing); (2) HOUSHO_MUSE_TC_SPLIT=all (split activations in every Tensor-Core product) with
# float16 K/V and (3) with float32 K/V (diagnosis), 2,675-token prompt, final residual; (4) reverse injection: the
# exact pass's residual fed into the GPU's layers 19-23, 25-27, 31, 35-37 (default configuration), dumps of those
# layers; (5) generation positions: token-by-token decode against the chunked pass. Not a timing. DRY=1: files only.
set -u
export OMP_NUM_THREADS=8
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
X=/home/shi3z/git/housho-ext/muse-study
P=$X/ref/prec
IDS=$X/ref/long2675.hf_ids.txt
BIN=$P/bin/muse_diag_dump.p3
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,clocks_throttle_reasons.active,memory.used --format=csv,noheader"
SP=872,964,1856,1882,2078,2420,2441,1021,1883,2674
[ -x $BIN ] && [ -r $M ] && [ -r $IDS ] && [ -r $X/ref/diag/long/L18.xf.f32 ] && [ -r $P/prompts/gen615.ids.txt ] || { echo "missing file"; exit 3; }
free_gb=$(df -BG --output=avail /home/shi3z | tail -1 | tr -dc 0-9)
[ "$free_gb" -ge 66 ] || { echo "not enough free disk: $free_gb GB"; exit 3; }
run() { # seconds, ids, output name, tool arguments (quoted), environment...
    local t=$1 ids=$2 n=$3 extra=$4; shift 4
    mkdir -p $P/runs/$n || exit 3
    if [ -n "${DRY:-}" ]; then echo "dry: $n timeout $t extra '$extra' env $*"; env "$@" true || echo "BAD ENV"; return; fi
    echo "==== RUN $n: $* $extra"
    env "$@" nice -n 10 timeout $t $BIN $M $ids $P/runs/$n $extra 2>&1 | tee $P/runs/$n.log | grep -E "muse_diag_dump|muse-glimmer|positions,|PREFILL|first difference|DONE|rror" | tail -6 | cut -c1-300
    echo "EXIT $n ${PIPESTATUS[0]}"
}
[ -n "${DRY:-}" ] || { echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN; }
run 60 $IDS long2675/D_p3 "--special $SP"
[ -n "${DRY:-}" ] || { cmp $P/runs/long2675/D_p3/hash.u64 $P/dump/fast/hash.u64 && echo "DEFAULT BITS UNCHANGED (all logits of all positions, new binary against the dump of the muse-spa binary)"; }
run 80 $IDS long2675/split_all "--dump --layers 51 --special $SP" HOUSHO_MUSE_TC_SPLIT=all
run 120 $IDS long2675/split_all_kv32 "--dump --layers 51 --special $SP" HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_KV_F32=1 HOUSHO_MUSE_ATTN=ref
run 120 $IDS long2675/inject "--dump --layers 19-23,25-27,31,35-37 --inject $X/ref/diag/long --inject-layers 19-23,25-27,31,35-37"
run 90 $P/prompts/gen615.ids.txt gen615/D_tbt "--tbt 215"
[ -n "${DRY:-}" ] || echo "end $(date -Is) gpu $($Q)"
