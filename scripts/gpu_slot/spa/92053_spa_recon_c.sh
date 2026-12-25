#!/bin/bash
# Reconciliation of the long-prompt maximum (muse-diag: 0.014 with float32 K/V; 9204: 0.5-1.3): float16 K/V with scalar linears: fast attention without and with the ring, tc attention; then the default (tc linears, fast, ring).
# One switch at a time; teacher forcing of the three reference prompts, current build. Not a timing. DRY=1: files only.
set -u
export OMP_NUM_THREADS=8
S=/tmp/claude-1000/s/361883821474/scratchpad
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
R=/home/shi3z/git/housho-ext/muse-study/ref
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,clocks_throttle_reasons.active,memory.used --format=csv,noheader"
BIN=$S/spa/bin/muse_cuda_check.v10
[ -x $BIN ] && [ -r $M ] && [ -d $R ] && [ -d $S/muse2 ] && [ -d $S/int/gpu_fast_ring ] || { echo "missing file"; exit 3; }
run() { # seconds, name, environment...
    t=$1; n=$2; shift 2
    mkdir -p $S/spa/recon/$n || exit 3
    if [ -n "${DRY:-}" ]; then echo "dry: $n timeout $t env $*"; env "$@" true || echo "BAD ENV"; return; fi
    echo "==== RUN $n: $*"
    env "$@" nice -n 10 timeout $t $BIN $M --ref $R --cpu $S/muse2 --out $S/spa/recon/$n --other $S/int/gpu_fast_ring --sections tf 2>&1 | tee $S/spa/recon/$n.log | grep -E "muse|kernel family|attention kernel|norms|GPU vs reference B|argmax differs|DONE|rror|EXCEPTION" | cut -c1-330
    echo "EXIT $n ${PIPESTATUS[0]}"
}
[ -n "${DRY:-}" ] || { echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN; }
run 250 f16_scalar_fast_ring0 HOUSHO_MUSE_GEMM=scalar HOUSHO_MUSE_ATTN=fast HOUSHO_MUSE_KV_RING=0
run 250 f16_scalar_fast_ring1 HOUSHO_MUSE_GEMM=scalar HOUSHO_MUSE_ATTN=fast HOUSHO_MUSE_KV_RING=1
run 250 f16_scalar_tc_ring1 HOUSHO_MUSE_GEMM=scalar HOUSHO_MUSE_ATTN=tc HOUSHO_MUSE_KV_RING=1
run 100 f16_tc_fast_ring1 HOUSHO_MUSE_GEMM=tc HOUSHO_MUSE_ATTN=fast HOUSHO_MUSE_KV_RING=1
[ -n "${DRY:-}" ] || echo "end $(date -Is) gpu $($Q)"
