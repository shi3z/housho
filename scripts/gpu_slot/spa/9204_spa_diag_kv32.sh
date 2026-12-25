#!/bin/bash
# (9202 / 9203 stopped after the short prompt: the output directory did not exist; script defect, no result)
# Diagnosis (a): the three reference prompts with float32 K/V rows (HOUSHO_MUSE_KV_F32=1, diagnosis switch): reference
# attention kernel, and the tensor-core kernel on float32 rows (two float16 terms per K/V value; then with every
# accuracy variant on). Teacher forcing only. Not a timing. ~20 GiB, < 10 min.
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
run kv32_ref HOUSHO_MUSE_KV_F32=1 HOUSHO_MUSE_ATTN=ref
run kv32_tc HOUSHO_MUSE_KV_F32=1 HOUSHO_MUSE_ATTN=tc
run kv32_tc_diag15 HOUSHO_MUSE_KV_F32=1 HOUSHO_MUSE_ATTN=tc HOUSHO_MUSE_ATTN_TC_DIAG=15
echo "end $(date -Is) gpu $($Q)"
