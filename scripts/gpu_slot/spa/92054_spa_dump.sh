#!/bin/bash
# Layer-wise error tracing: one teacher-forced pass of the 2,675-token prompt with dumps of K, V (float32, before the
# cast), gated attention output and the residual after both branches, every layer and position (tests/muse_diag_dump),
# for the default (Tensor-Core linears, fast attention, float16 K/V) and for tc attention (experimental kernel that
# fails the long-prompt limits). 10 GB each into the scratchpad. Not a timing. DRY=1: files and directories only.
set -u
export OMP_NUM_THREADS=8
S=/tmp/claude-1000/s/361883821474/scratchpad
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
IDS=/home/shi3z/git/housho-ext/muse-study/ref/long2675.hf_ids.txt
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,clocks_throttle_reasons.active,memory.used --format=csv,noheader"
BIN=$S/spa/bin/muse_diag_dump.v10
[ -x $BIN ] && [ -r $M ] && [ -r $IDS ] || { echo "missing file"; exit 3; }
run() { # name, environment...
    n=$1; shift
    mkdir -p $S/spa/dump/$n || exit 3
    if [ -n "${DRY:-}" ]; then echo "dry: $n env $*"; env "$@" true || echo "BAD ENV"; return; fi
    echo "==== RUN $n: $*"
    env "$@" nice -n 10 timeout 400 $BIN $M $IDS $S/spa/dump/$n --dump --special 872,964,1856,1882,2078,2420,2441,1021,1883,2674 2>&1 | tee $S/spa/dump/$n.log | cut -c1-300
    echo "EXIT $n ${PIPESTATUS[0]}"
}
[ -n "${DRY:-}" ] || { echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN; }
run fast HOUSHO_MUSE_ATTN=fast
run tc HOUSHO_MUSE_ATTN=tc
[ -n "${DRY:-}" ] || echo "end $(date -Is) gpu $($Q)"
