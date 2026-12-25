#!/bin/bash
# Precision study, stage 3 (CPU, EMULATED): K/V storage formats for the GLOBAL layers below a depth.
#   emu_kv.sh <prompt> <name> <threads> <depth> <format of the global layers below depth> [format of the sliding layers below depth = x] [N: int8 low term of the split products, scale per N inputs]
# Base: products split (exact) and sliding-layer K/V as two planes (float32) in layers 0..depth-1; float16
# products and float16 K/V from depth on; RoPE angles in float64. Output $P/emu/<prompt>_kv_<name>.
P=/home/shi3z/git/housho-ext/muse-study/ref/prec
p=$1; n=$2; th=$3; d=$4; g=$5; l=${6:-x}; lo8=${7:-}
ids=$P/prompts/$p.ids.txt; [ $p = long2675 ] && ids=/home/shi3z/git/housho-ext/muse-study/ref/long2675.hf_ids.txt
G=""; L=""
for ((i = 0; i < d; i++)); do if [ $((i % 4)) = 3 ]; then G="$G+$i"; else L="$L+$i"; fi; done
"$(dirname "$0")/emu_run.sh" $ids ${p}_kv_$n $th --rope64 1 --act16 "all@$d-51,-head" --kvfmt "f16@$d-51,$l@${L#+},$g@${G#+}" ${lo8:+--lo8 "$lo8@0-$((d - 1))"}
