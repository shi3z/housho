#!/bin/bash
# Precision study, task 4: selective split activations (HOUSHO_MUSE_TC_SPLIT, default off) with float32 K/V
# (diagnosis switch): which layers / products need the precision. Final residual of every position (--dump
# --layers 51), 2,675-token prompt for the variants; the complete arm and the layer-0..39 arm on the other prompts.
# Not a timing. <= 14 min. DRY=1: files and environment only (no GPU).
set -u
export OMP_NUM_THREADS=8
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
X=/home/shi3z/git/housho-ext/muse-study
P=$X/ref/prec
BIN=$P/bin/muse_diag_dump.p3
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,clocks_throttle_reasons.active,memory.used --format=csv,noheader"
K32="HOUSHO_MUSE_KV_F32=1 HOUSHO_MUSE_ATTN=ref"
[ -x $BIN ] && [ -r $M ] && [ -r $X/ref/long2675.hf_ids.txt ] || { echo "missing file"; exit 3; }
for p in code1500 ja3100 agent4200 gen615; do [ -r $P/prompts/$p.ids.txt ] || { echo "missing prompt $p"; exit 3; }; done
free_gb=$(df -BG --output=avail /home/shi3z | tail -1 | tr -dc 0-9)
[ "$free_gb" -ge 64 ] || { echo "not enough free disk: $free_gb GB"; exit 3; }
run() { # seconds, ids, output name, environment...
    local t=$1 ids=$2 n=$3; shift 3
    mkdir -p $P/runs/$n || exit 3
    if [ -n "${DRY:-}" ]; then echo "dry: $n timeout $t env $*"; env "$@" true || echo "BAD ENV"; return; fi
    echo "==== RUN $n: $*"
    env "$@" nice -n 10 timeout $t $BIN $M $ids $P/runs/$n --dump --layers 51 2>&1 | tee $P/runs/$n.log | grep -E "muse-glimmer: HOUSHO|DONE|rror" | tail -3 | cut -c1-300
    echo "EXIT $n ${PIPESTATUS[0]}"
}
[ -n "${DRY:-}" ] || { echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN; }
L=$X/ref/long2675.hf_ids.txt
run 55 $L long2675/sel_0-39 HOUSHO_MUSE_TC_SPLIT=all@0-39,head $K32
run 55 $L long2675/sel_0-31 HOUSHO_MUSE_TC_SPLIT=all@0-31,head $K32
run 55 $L long2675/sel_0-43 HOUSHO_MUSE_TC_SPLIT=all@0-43,head $K32
run 55 $L long2675/sel_16-43 HOUSHO_MUSE_TC_SPLIT=all@16-43,head $K32
run 55 $L long2675/sel_qk HOUSHO_MUSE_TC_SPLIT=q,k,head $K32
run 55 $L long2675/sel_attn HOUSHO_MUSE_TC_SPLIT=h1,o,head $K32
run 55 $L long2675/sel_ffn HOUSHO_MUSE_TC_SPLIT=fgate,fup,fdown,head $K32
for p in code1500 ja3100 agent4200 gen615; do
    run 70 $P/prompts/$p.ids.txt $p/split_all_kv32 HOUSHO_MUSE_TC_SPLIT=all $K32
done
for p in code1500 ja3100; do
    run 60 $P/prompts/$p.ids.txt $p/sel_0-39 HOUSHO_MUSE_TC_SPLIT=all@0-39,head $K32
    run 50 $P/prompts/$p.ids.txt $p/split_all HOUSHO_MUSE_TC_SPLIT=all
done
[ -n "${DRY:-}" ] || echo "end $(date -Is) gpu $($Q)"
