#!/bin/bash
# Precision study, task 5: metrics of the GPU runs of one prompt against its exact pass (CPU only).
#   run_metrics.sh <prompt name> <ranges or -> <threads> NAME[,head16] ...
# Runs are directories $P/runs/<prompt>/<NAME>; the exact pass is $P/emu/<prompt>_exact (scripts/prec/emu.py).
set -u
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
X=/home/shi3z/git/housho-ext/muse-study
P=$X/ref/prec
n=$1; ranges=$2; th=$3; shift 3
specs=()
for r in "$@"; do name=${r%%,*}; flag=""; [ "$r" != "$name" ] && flag=",${r#*,}"; specs+=("$name=$P/runs/$n/$name$flag"); done
mkdir -p $P/metrics
ra=(); [ "$ranges" != "-" ] && ra=(--ranges "$ranges")
CUDA_VISIBLE_DEVICES= $X/venv-hf/bin/python3 -I "$(dirname "$0")/metrics.py" $M $X/tools $P/metrics/$n.json --ref $P/emu/${n}_exact "${specs[@]}" --threads $th "${ra[@]}" 2> /dev/null | grep -v "Warn\|raw =" > $P/metrics/$n.log
