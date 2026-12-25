#!/bin/bash
# Muse Glimmer, branch muse-spa: HOUSHO_MUSE_ATTN=tc (tensor-core attention, EXPERIMENTAL) with the default products and the
# ring K/V: the three reference prompts against reference B (the tool's fixed limits), chunk / batch invariance, greedy
# sample against the recorded ids, fork / COW / eviction; --other: the fast-attention run of muse-int (differences are
# expected, tc has other bits). ~19 GiB, < 13 min.
set -u
export OMP_NUM_THREADS=8
S=/tmp/claude-1000/s/361883821474/scratchpad
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
R=/home/shi3z/git/housho-ext/muse-study/ref
IDS=$R/long2675.hf_ids.txt
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,clocks_throttle_reasons.active,memory.used --format=csv,noheader"
cool() { for i in $(seq 1 12); do t=$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader); [ "$t" -le 68 ] && break; sleep 10; done; echo "after waiting: $(date -Is) gpu $($Q)"; }
BIN=$S/spa/bin/muse_cuda_check.v7
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN
HOUSHO_MUSE_ATTN=tc nice -n 10 timeout 760 $BIN $M --ref $R --cpu $S/muse2 --out $S/spa/gpu_tc --other $S/int/gpu_fast_ring --gen-ref $S/tc/scalar_gen_ids.txt --sections tf,chunk,batch,gen,fork --gen 200 2>&1 | tee $S/spa/log/core_tc.log | grep -vE "^\s*$" | cut -c1-400
echo "EXIT ${PIPESTATUS[0]}"
echo "end $(date -Is) gpu $($Q)"
