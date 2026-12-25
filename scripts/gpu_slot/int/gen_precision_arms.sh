#!/bin/bash
# Writes (does NOT queue) the slot scripts of the precision pilot on the SECOND binary (amendment 4 of
# docs/muse-precision-ab-protocol.md): arms A (default), B (high precision), C (j3_28); seeds 2202 and 3303 with all
# three arms in rotated order, seed 1101 with C and a fresh A (the first pair of seed 1101 ran on the first binary).
# usage: gen_precision_arms.sh <serve bin dir under $S/int> <kv gib> <binary tag used in job names, e.g. b2>
set -u
BIN=${1:?serve bin dir}; KV=${2:?kv gib}; TAG=${3:?binary tag}
D=$(dirname "$0")
envB='HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_KV_LO=all'
envC='HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_KV_LO8=0-27'
G='L=/tmp/claude-1000/s/361883821474/scratchpad/gpu_slot.done/3zzb9e35z_int_prec_identity2.sh.log; [ "$(grep -c "default EQUAL to muse-int" $L 2>/dev/null)" = 3 ] || { echo "identity guard of the default arm on this binary missing or failed: not started"; exit 6; }'
i=0
for run in 2202:B 2202:C 2202:A 3303:C 3303:A 3303:B 1101:C 1101:A; do
  i=$((i + 1)); seed=${run%%:*}; arm=${run##*:}
  name=3zzbf${i}_int_prec_p8_${arm}_s${seed}_$TAG
  case $arm in A) env="";; B) env="$envB";; C) env="$envC";; esac
  "$D/gen_agent_run.sh" $name muse_prec_p8_${arm}_s${seed}_$TAG precision 8 1 48000 48 $KV $BIN ",\"seed\":$seed" "$env" "precision PILOT, arm $arm, seed $seed, binary $TAG (docs/muse-precision-ab-protocol.md, amendment 4)"
  sed -i 's/-le 70 \] \&\& break/-le 68 ] \&\& break/' "$D/$name.sh"
  sed -i 's|^HL=\$!$|HL=$!\n( while true; do nvidia-smi -i 0 --query-gpu=memory.used,temperature.gpu,clocks.sm --format=csv,noheader,nounits; sleep 30; done ) > $OUT/${JOB}_gpu.csv 2>/dev/null \&\nGS=$!|; s|^kill \$HL \$SL 2>/dev/null$|kill $HL $SL $GS 2>/dev/null\necho "peak VRAM $(sort -n $OUT/${JOB}_gpu.csv \| tail -1 \| cut -d, -f1) MiB, max temperature $(cut -d, -f2 $OUT/${JOB}_gpu.csv \| sort -n \| tail -1) C, min clock $(cut -d, -f3 $OUT/${JOB}_gpu.csv \| sort -n \| head -1) MHz"|' "$D/$name.sh"
  { head -1 "$D/$name.sh"; echo "$G"; tail -n +2 "$D/$name.sh"; } > "$D/$name.sh.tmp" && mv "$D/$name.sh.tmp" "$D/$name.sh" && chmod +x "$D/$name.sh"
  echo "$D/$name.sh"
done
