#!/bin/bash
# Precision study, stage 3: the candidate third configuration with the int8 low term at depth 28
#   HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_TC_SPLIT_FORM=lo8 HOUSHO_MUSE_KV_LO=0-27   (ring on by default)
# muse_cuda_check: teacher forcing of the three reference prompts, chunk invariance (64 / 333 rows, token by token:
# prefill = decode), batch invariance, fork / copy on write / eviction to the host tier and back: bit identity of all
# logits in every case. Then prefill vs token-by-token decode on the 2,675-token prompt from position 2,049 on (the
# window slides), compared with the bits of slot 850. <= 12 min. DRY=1: files and environment only.
set -u
export OMP_NUM_THREADS=8
S=/tmp/claude-1000/s/361883821474/scratchpad
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
X=/home/shi3z/git/housho-ext/muse-study
P=$X/ref/prec
BIN=$P/bin/muse_cuda_check.p10
DBIN=$P/bin/muse_diag_dump.p10
O=$P/arm/core_lo8
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,clocks_throttle_reasons.active,memory.used --format=csv,noheader"
E="HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_TC_SPLIT_FORM=lo8 HOUSHO_MUSE_KV_LO=0-27 HOUSHO_MUSE_KV_VERBOSE=1"
[ -x $BIN ] && [ -x $DBIN ] && [ -r $M ] && [ -r $X/ref/long2675.hf_ids.txt ] && [ -d $S/muse2 ] || { echo "missing file"; exit 3; }
mkdir -p $O $P/runs/long2675/lo8_28_tbt || exit 3
if [ -n "${DRY:-}" ]; then env $E true && echo "dry: env ok: $E"; ls $X/ref/short.torch.json $S/muse2/chat957.cpu.json > /dev/null && echo "dry: references present"; exit 0; fi
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN $DBIN
env $E nice -n 10 timeout 480 $BIN $M --ref $X/ref --cpu $S/muse2 --out $O --sections tf,chunk,batch,fork 2>&1 | tee $O/core.log | grep -E "HOUSHO_MUSE|KV ring|bit-identical|INVARIANCE|fork|eviction|top-1|DIFFERENT|rror|EXCEPTION" | cut -c1-260 | tail -n 60
echo "EXIT core ${PIPESTATUS[0]} $(date -Is) gpu $($Q)"
env $E nice -n 10 timeout 200 $DBIN $M $X/ref/long2675.hf_ids.txt $P/runs/long2675/lo8_28_tbt --tbt 2049 2>&1 | tee $P/runs/long2675/lo8_28_tbt.log | grep -E "PREFILL|first difference|DONE|rror" | cut -c1-300
echo "EXIT tbt ${PIPESTATUS[0]}"
cmp -s $P/runs/long2675/lo8_28_tbt/hash.u64 $P/runs/long2675/d_lo8_28/hash.u64 && echo "BITS EQUAL: int8 low term at depth 28, this process vs slot 850" || echo "BITS DIFFER: int8 low term at depth 28 vs slot 850"
echo "end $(date -Is) gpu $($Q)"
