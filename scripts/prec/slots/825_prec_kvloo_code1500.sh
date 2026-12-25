#!/bin/bash
# Precision study, stage 2 (written by scripts/prec/make_arm_slot.py 825_prec_kvloo_code1500 code1500 p9 40 kvloo): set "kvloo"
# on the prompt code1500: 13 arms, one process each, final residual dumped. Not a timing.
# <= 9 min. DRY=1: environment only.
set -u
export OMP_NUM_THREADS=8
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
X=/home/shi3z/git/housho-ext/muse-study
P=$X/ref/prec
IDS=$P/prompts/code1500.ids.txt
BIN=$P/bin/muse_diag_dump.p9
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,clocks_throttle_reasons.active,memory.used --format=csv,noheader"
[ -x $BIN ] && [ -r $M ] && [ -r $IDS ] || { echo "missing file"; exit 3; }
run() { # output name, environment...
    local n=$1; shift
    if [ -n "${DRY:-}" ]; then echo "dry: $n env $*"; env "$@" true || echo "BAD ENV"; return; fi
    mkdir -p $P/runs/code1500/$n || exit 3
    env "$@" nice -n 10 timeout 40 $BIN $M $IDS $P/runs/code1500/$n --dump --layers 51 > $P/runs/code1500/$n.log 2>&1
    echo "EXIT $n $? $(grep -c 'MUSE_DIAG_DUMP DONE' $P/runs/code1500/$n.log) $(grep -m1 -o 'K/V of [0-9]* layers' $P/runs/code1500/$n.log)"
}
[ -n "${DRY:-}" ] || { echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN; }
run kvloo_g00 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_KV_I16=0-3 HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_KV_LO=4-51
run kvloo_g01 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_KV_I16=4-7 HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_KV_LO=0-3+8-51
run kvloo_g02 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_KV_I16=8-11 HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_KV_LO=0-7+12-51
run kvloo_g03 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_KV_I16=12-15 HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_KV_LO=0-11+16-51
run kvloo_g04 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_KV_I16=16-19 HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_KV_LO=0-15+20-51
run kvloo_g05 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_KV_I16=20-23 HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_KV_LO=0-19+24-51
run kvloo_g06 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_KV_I16=24-27 HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_KV_LO=0-23+28-51
run kvloo_g07 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_KV_I16=28-31 HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_KV_LO=0-27+32-51
run kvloo_g08 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_KV_I16=32-35 HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_KV_LO=0-31+36-51
run kvloo_g09 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_KV_I16=36-39 HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_KV_LO=0-35+40-51
run kvloo_g10 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_KV_I16=40-43 HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_KV_LO=0-39+44-51
run kvloo_g11 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_KV_I16=44-47 HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_KV_LO=0-43+48-51
run kvloo_g12 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_KV_I16=48-51 HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_KV_LO=0-47
[ -n "${DRY:-}" ] || echo "end $(date -Is) gpu $($Q)"
