#!/bin/bash
# Precision study, task 5: the 8,699-token prompt with the scalar linears (float32 activations): A = float32 K/V,
# B = float16 K/V, reference attention arithmetic. Final residual of every position. Not a timing. DRY=1: files and directories only.
set -u
export OMP_NUM_THREADS=8
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
P=/home/shi3z/git/housho-ext/muse-study/ref/prec
BIN=$P/bin/muse_diag_dump.p2
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,clocks_throttle_reasons.active,memory.used --format=csv,noheader"
[ -x $BIN ] && [ -r $M ] || { echo "missing file"; exit 3; }
for n in doc8700; do [ -r $P/prompts/$n.ids.txt ] || { echo "missing prompt $n"; exit 3; }; done
run() { # seconds, prompt name, config, environment...
    local t=$1 n=$2/$3 ids=$P/prompts/$2.ids.txt; shift 3
    mkdir -p $P/runs/$n || exit 3
    if [ -n "${DRY:-}" ]; then echo "dry: $n timeout $t env $*"; env "$@" true || echo "BAD ENV"; return; fi
    echo "==== RUN $n: $*"
    env "$@" nice -n 10 timeout $t $BIN $M $ids $P/runs/$n --dump --layers 51 2>&1 | tee $P/runs/$n.log | grep -E "muse_diag_dump|positions,|DONE|rror" | tail -3 | cut -c1-300
    echo "EXIT $n ${PIPESTATUS[0]}"
    rm -f $P/runs/$n/L51.k.f32 $P/runs/$n/L51.v.f32 $P/runs/$n/L51.att.f32 $P/runs/$n/L51.xa.f32
}
[ -n "${DRY:-}" ] || { echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN; }
run 420 doc8700 A HOUSHO_MUSE_GEMM=scalar HOUSHO_MUSE_KV_F32=1 HOUSHO_MUSE_ATTN=ref
run 420 doc8700 B HOUSHO_MUSE_GEMM=scalar HOUSHO_MUSE_ATTN=ref
[ -n "${DRY:-}" ] || echo "end $(date -Is) gpu $($Q)"
