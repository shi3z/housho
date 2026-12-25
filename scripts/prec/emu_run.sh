#!/bin/bash
# One emulated configuration of a prompt (CPU): emu_run.sh <ids file> <output name under $P/emu> <threads> <emu.py switches...>
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
X=/home/shi3z/git/housho-ext/muse-study
P=$X/ref/prec
ids=$1; n=$2; th=$3; shift 3
CUDA_VISIBLE_DEVICES= nice -n 4 $X/venv-hf/bin/python3 -I "$(dirname "$0")/emu.py" $M $ids $P/emu/$n $X/tools --threads $th "$@" > $P/emu/$n.log 2>&1
echo "$n done $(date -Is) $(tail -1 $P/emu/$n.log)" >> $P/emu/emu.done
