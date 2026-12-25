#!/bin/bash
# Writes (does NOT queue) the six slot scripts of the precision A/B on real agents
# (docs/muse-precision-ab-protocol.md): seeds 1101 / 2202 / 3303, order A B, B A, A B, 8 pilot tasks x 1, 8 concurrent, budget 48,000.
# usage: gen_precision_ab.sh <serve bin dir under $S/int> <kv gib arm A> <kv gib arm B> '<environment of the fix arm, VAR=value ...>'
#   e.g. gen_precision_ab.sh bin_serve16 24 48 'HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_KV_F32=1 HOUSHO_MUSE_ATTN=tc'
set -u
BIN=${1:?serve bin dir}; KVA=${2:?kv gib A}; KVB=${3:?kv gib B}; FIX=${4:?environment of the fix arm}
D=$(dirname "$0")
i=0
for run in 1101:A 1101:B 2202:B 2202:A 3303:A 3303:B; do      # amendment 1: three seeds, order A B, B A, A B
  i=$((i + 1)); seed=${run%%:*}; arm=${run##*:}
  name=3zzbf${i}_int_prec_p8_${arm}_s$seed
  if [ $arm = A ]; then kv=$KVA; env=""; else kv=$KVB; env="$FIX"; fi
  "$D/gen_agent_run.sh" $name muse_prec_p8_${arm}_s$seed precision 8 1 48000 48 $kv $BIN ",\"seed\":$seed" "$env" "precision PILOT, arm $arm, seed $seed (docs/muse-precision-ab-protocol.md, amendment 1)"
  sed -i 's/-le 70 \] \&\& break/-le 68 ] \&\& break/' "$D/$name.sh"
  # amendment 2: peak VRAM, temperature and clock sampled every 30 s
  sed -i 's|^HL=\$!$|HL=$!\n( while true; do nvidia-smi -i 0 --query-gpu=memory.used,temperature.gpu,clocks.sm --format=csv,noheader,nounits; sleep 30; done ) > $OUT/${JOB}_gpu.csv 2>/dev/null \&\nGS=$!|; s|^kill \$HL \$SL 2>/dev/null$|kill $HL $SL $GS 2>/dev/null\necho "peak VRAM $(sort -n $OUT/${JOB}_gpu.csv \| tail -1 \| cut -d, -f1) MiB, max temperature $(cut -d, -f2 $OUT/${JOB}_gpu.csv \| sort -n \| tail -1) C, min clock $(cut -d, -f3 $OUT/${JOB}_gpu.csv \| sort -n \| head -1) MHz"|' "$D/$name.sh"
  echo "$D/$name.sh"
done
