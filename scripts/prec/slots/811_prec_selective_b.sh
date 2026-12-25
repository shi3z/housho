#!/bin/bash
# Precision study, task 4, second part of 809: the complete arm (split activations + float32 K/V), the layer-0..39
# arm and the float32-row Tensor-Core attention arm on the agent transcript, the generation prompt and the
# 8,700-token prompt. Final residual of every position (--dump --layers 51). Not a timing. <= 14 min. DRY=1: files and environment only (no GPU).
set -u
export OMP_NUM_THREADS=8
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
X=/home/shi3z/git/housho-ext/muse-study
P=$X/ref/prec
BIN=$P/bin/muse_diag_dump.p3
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,clocks_throttle_reasons.active,memory.used --format=csv,noheader"
K32="HOUSHO_MUSE_KV_F32=1 HOUSHO_MUSE_ATTN=ref"
[ -x $BIN ] && [ -r $M ] && [ -r $X/ref/long2675.hf_ids.txt ] || { echo "missing file"; exit 3; }
for p in doc8700 agent4200 gen615; do [ -r $P/prompts/$p.ids.txt ] || { echo "missing prompt $p"; exit 3; }; done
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
TC32="HOUSHO_MUSE_KV_F32=1 HOUSHO_MUSE_ATTN=tc"
run 70 $P/prompts/agent4200.ids.txt agent4200/sel_0-39 HOUSHO_MUSE_TC_SPLIT=all@0-39,head $K32
run 50 $P/prompts/agent4200.ids.txt agent4200/split_all HOUSHO_MUSE_TC_SPLIT=all
run 60 $P/prompts/agent4200.ids.txt agent4200/split_all_tc32 HOUSHO_MUSE_TC_SPLIT=all $TC32
run 60 $P/prompts/agent4200.ids.txt agent4200/sel_0-39_tc32 HOUSHO_MUSE_TC_SPLIT=all@0-39,head $TC32
run 50 $P/prompts/gen615.ids.txt gen615/sel_0-39 HOUSHO_MUSE_TC_SPLIT=all@0-39,head $K32
run 50 $P/prompts/gen615.ids.txt gen615/split_all_tc32 HOUSHO_MUSE_TC_SPLIT=all $TC32
run 200 $P/prompts/doc8700.ids.txt doc8700/split_all_kv32 HOUSHO_MUSE_TC_SPLIT=all $K32
run 200 $P/prompts/doc8700.ids.txt doc8700/sel_0-39 HOUSHO_MUSE_TC_SPLIT=all@0-39,head $K32
run 90 $P/prompts/doc8700.ids.txt doc8700/split_all_tc32 HOUSHO_MUSE_TC_SPLIT=all $TC32
[ -n "${DRY:-}" ] || echo "end $(date -Is) gpu $($Q)"
