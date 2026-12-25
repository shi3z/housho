#!/bin/bash
# Precision study, stage 2: metrics of runs of one prompt against a chosen reference pass (CPU only).
#   run_metrics2.sh <prompt> <reference: exact | rope64 | f64> <tag> <threads> SPEC ...
# SPEC: NAME[,head16] = GPU run $P/runs/<prompt>/NAME; emu:NAME[,head16] = emulation $P/emu/NAME (shown as NAME).
# Reference: $P/emu/<prompt>_<reference> (exact = float32 pass with float32 RoPE angles, the old reference B;
# rope64 = float32 pass with float64 angles; f64 = float64 pass, the yardstick).
# Output: $P/metrics2/<prompt>.<reference>.<tag>.json and .log (the old $P/metrics files are never overwritten).
set -u
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
X=/home/shi3z/git/housho-ext/muse-study
P=$X/ref/prec
n=$1; ref=$2; tag=$3; th=$4; shift 4
[ -r $P/emu/${n}_$ref/final.f32 ] || { echo "no reference $P/emu/${n}_$ref"; exit 3; }
specs=()
for r in "$@"; do
    name=${r%%,*}; flag=""; [ "$r" != "$name" ] && flag=",${r#*,}"
    if [ "${name#emu:}" != "$name" ]; then name=${name#emu:}; specs+=("$name=$P/emu/$name$flag"); else specs+=("$name=$P/runs/$n/$name$flag"); fi
done
mkdir -p $P/metrics2
o=$P/metrics2/$n.$ref.$tag
CUDA_VISIBLE_DEVICES= nice -n 4 $X/venv-hf/bin/python3 -I "$(dirname "$0")/metrics.py" $M $X/tools $o.json --ref $P/emu/${n}_$ref "${specs[@]}" --threads $th 2> $o.err | grep -v "Warn\|raw =" > $o.log
echo "$n.$ref.$tag done $(date -Is)" >> $P/metrics2/done
