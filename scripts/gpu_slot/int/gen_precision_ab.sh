#!/bin/bash
# Writes (does NOT queue) the four slot scripts of the precision A/B on real agents
# (docs/muse-precision-ab-protocol.md): order A1 B1 B2 A2, 8 pilot tasks x 1, 8 concurrent, budget 48,000.
# usage: gen_precision_ab.sh <serve bin dir under $S/int> <kv gib arm A> <kv gib arm B> '<environment of the fix arm, VAR=value ...>'
#   e.g. gen_precision_ab.sh bin_serve16 24 48 'HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_KV_F32=1 HOUSHO_MUSE_ATTN=tc'
set -u
BIN=${1:?serve bin dir}; KVA=${2:?kv gib A}; KVB=${3:?kv gib B}; FIX=${4:?environment of the fix arm}
D=$(dirname "$0")
i=0
for run in A1 B1 B2 A2; do
  i=$((i + 1)); arm=${run:0:1}
  name=3zzbf${i}_int_prec_p8_$run
  if [ $arm = A ]; then kv=$KVA; env=""; else kv=$KVB; env="$FIX"; fi
  "$D/gen_agent_run.sh" $name muse_prec_p8_$run precision 8 1 48000 48 $kv $BIN "" "$env" "precision A/B, arm $arm (run $run of A1 B1 B2 A2), docs/muse-precision-ab-protocol.md"
  sed -i 's/-le 70 \] \&\& break/-le 68 ] \&\& break/' "$D/$name.sh"
  echo "$D/$name.sh"
done
