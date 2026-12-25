#!/bin/bash
# Precision study, speed cost of the precision arms: whole decode step of 1 / 8 / 32 / 64 forked rows at a 2,048
# prefix and one 1,024-row prompt chunk at position 2,048, for (a) the default, (b) HOUSHO_MUSE_TC_SPLIT=all (split
# activations in every Tensor-Core product, float16 K/V), (c) configuration A (scalar float32 linears + float32
# K/V): the float32-grade bound. One process per arm and mode, arms interleaved, each cell started at <= 68 C
# (bounded wait by the tool); temperature and clock printed around every process. <= 14 min. DRY=1: arguments only.
set -u
export OMP_NUM_THREADS=8
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
X=/home/shi3z/git/housho-ext/muse-study
P=$X/ref/prec
IDS=$X/ref/long2675.hf_ids.txt
BIN=$P/bin/muse_attn_forkgrid.p3
O=$P/speed
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,clocks_throttle_reasons.active,power.draw,memory.used --format=csv,noheader"
mkdir -p $O || exit 3
[ -x $BIN ] && [ -r $M ] && [ -r $IDS ] || { echo "missing file"; exit 3; }
DEC="--mode forkdec --prefix 2048 --private 0 --seqs 1,8,32,64 --kv-gib 6 --steps 8 --cool-max 15"
PRE="--mode prefill --at 2048 --chunks 1024 --kv-gib 6 --cool-max 15"
run() { # seconds, tag, mode arguments (quoted), environment...
    local t=$1 tag=$2 args=$3; shift 3
    if [ -n "${DRY:-}" ]; then env "$@" $BIN $M $IDS $args --dry-run | tail -1; echo "dry: $tag timeout $t env $*"; return; fi
    echo "==== ARM $tag: $* | before: $($Q)"
    env "$@" nice -n 10 timeout $t $BIN $M $IDS $args 2>&1 | tee $O/$tag.log | grep -E "^FORKDEC|^PREFILL|HOUSHO_MUSE|DONE|rror" | cut -c1-420
    echo "EXIT $tag ${PIPESTATUS[0]} | after: $($Q)"
}
[ -n "${DRY:-}" ] || { echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN; }
for rep in 1 2; do
run 100 dec_default_$rep "$DEC" HOUSHO_MUSE_ATTN=fast
run 100 dec_split_$rep "$DEC" HOUSHO_MUSE_ATTN=fast HOUSHO_MUSE_TC_SPLIT=all
done
run 110 dec_A "$DEC" HOUSHO_MUSE_GEMM=scalar HOUSHO_MUSE_KV_F32=1 HOUSHO_MUSE_ATTN=ref
run 80 pre_default "$PRE" HOUSHO_MUSE_ATTN=fast
run 80 pre_split "$PRE" HOUSHO_MUSE_ATTN=fast HOUSHO_MUSE_TC_SPLIT=all
run 110 pre_A "$PRE" HOUSHO_MUSE_GEMM=scalar HOUSHO_MUSE_KV_F32=1 HOUSHO_MUSE_ATTN=ref
[ -n "${DRY:-}" ] || echo "end $(date -Is) gpu $($Q)"
