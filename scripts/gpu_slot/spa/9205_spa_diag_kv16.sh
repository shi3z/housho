#!/bin/bash
# (9202 / 9203 stopped after the short prompt: the output directory did not exist; script defect, no result)
# Diagnosis (b): the three reference prompts with float16 K/V (the engine) and variants of the tensor-core attention
# arithmetic: 2 = three float16 terms of q and weights, 4 = weights scaled by 2^14 before the split, 8 = scores as
# float32 fma chains, 14 = all three; tc0 of the same binary again as the control. Teacher forcing only. Not a timing.
# ~19 GiB, < 13 min.
set -u
export OMP_NUM_THREADS=8
S=/tmp/claude-1000/s/361883821474/scratchpad
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
R=/home/shi3z/git/housho-ext/muse-study/ref
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,clocks_throttle_reasons.active,memory.used --format=csv,noheader"
BIN=$S/spa/bin/muse_cuda_check.v9
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN
run() { # name, environment...
    n=$1; shift
    mkdir -p $S/spa/diag/$n
    echo "==== RUN $n: $*"
    env "$@" nice -n 10 timeout 170 $BIN $M --ref $R --cpu $S/muse2 --out $S/spa/diag/$n --other $S/int/gpu_fast_ring --sections tf 2>&1 | tee $S/spa/diag/$n.log | grep -E "muse|attention kernel|GPU vs reference B|GPU vs the GPU run|argmax differs|DONE|rror|GPU before" | cut -c1-330
    echo "EXIT $n ${PIPESTATUS[0]}"
}
run kv16_tc HOUSHO_MUSE_ATTN=tc
run kv16_tc_diag14 HOUSHO_MUSE_ATTN=tc HOUSHO_MUSE_ATTN_TC_DIAG=14
run kv16_tc_diag8 HOUSHO_MUSE_ATTN=tc HOUSHO_MUSE_ATTN_TC_DIAG=8
run kv16_tc_diag2 HOUSHO_MUSE_ATTN=tc HOUSHO_MUSE_ATTN_TC_DIAG=2
run kv16_tc_diag4 HOUSHO_MUSE_ATTN=tc HOUSHO_MUSE_ATTN_TC_DIAG=4
echo "end $(date -Is) gpu $($Q)"
