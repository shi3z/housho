#!/bin/bash
# Precision study, task 4: split activations in every Tensor-Core product + float32 K/V rows read by the
# Tensor-Core attention kernel in its float32-row form (HOUSHO_MUSE_KV_F32=1 HOUSHO_MUSE_ATTN=tc: diagnosis form of
# muse-spa, two float16 terms per K/V value): accuracy (final residual, three prompts) and speed (decode rows
# 1/8/32/64 at a 2,048 prefix, one 1,024-row chunk at 2,048). <= 8 min. DRY=1: files and environment only.
set -u
export OMP_NUM_THREADS=8
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
X=/home/shi3z/git/housho-ext/muse-study
P=$X/ref/prec
IDS=$X/ref/long2675.hf_ids.txt
BIN=$P/bin/muse_diag_dump.p3
SBIN=$P/bin/muse_attn_forkgrid.p3
O=$P/speed
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,clocks_throttle_reasons.active,power.draw,memory.used --format=csv,noheader"
ENVS="HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_KV_F32=1 HOUSHO_MUSE_ATTN=tc"
mkdir -p $O || exit 3
[ -x $BIN ] && [ -x $SBIN ] && [ -r $M ] && [ -r $IDS ] && [ -r $P/prompts/ja3100.ids.txt ] && [ -r $P/prompts/code1500.ids.txt ] || { echo "missing file"; exit 3; }
run() { # seconds, ids, output name
    local t=$1 ids=$2 n=$3
    mkdir -p $P/runs/$n || exit 3
    if [ -n "${DRY:-}" ]; then echo "dry: $n timeout $t env $ENVS"; env $ENVS true || echo "BAD ENV"; return; fi
    echo "==== RUN $n: $ENVS"
    env $ENVS nice -n 10 timeout $t $BIN $M $ids $P/runs/$n --dump --layers 51 2>&1 | tee $P/runs/$n.log | grep -E "muse-glimmer: HOUSHO|muse_attn_tc|DONE|rror" | tail -4 | cut -c1-300
    echo "EXIT $n ${PIPESTATUS[0]}"
}
speed() { # seconds, tag, mode arguments (quoted)
    local t=$1 tag=$2 args=$3
    if [ -n "${DRY:-}" ]; then env $ENVS $SBIN $M $IDS $args --dry-run | tail -1; echo "dry: $tag timeout $t"; return; fi
    echo "==== ARM $tag: $ENVS | before: $($Q)"
    env $ENVS nice -n 10 timeout $t $SBIN $M $IDS $args 2>&1 | tee $O/$tag.log | grep -E "^FORKDEC|^PREFILL|DONE|rror" | cut -c1-420
    echo "EXIT $tag ${PIPESTATUS[0]} | after: $($Q)"
}
[ -n "${DRY:-}" ] || { echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN $SBIN; }
run 60 $IDS long2675/split_all_tc32
run 60 $P/prompts/ja3100.ids.txt ja3100/split_all_tc32
run 50 $P/prompts/code1500.ids.txt code1500/split_all_tc32
speed 110 dec_split_tc32 "--mode forkdec --prefix 2048 --private 0 --seqs 1,8,32,64 --kv-gib 6 --steps 8 --cool-max 15"
speed 100 pre_split_tc32 "--mode prefill --at 2048 --chunks 1024 --kv-gib 6 --cool-max 15"
[ -n "${DRY:-}" ] || echo "end $(date -Is) gpu $($Q)"
