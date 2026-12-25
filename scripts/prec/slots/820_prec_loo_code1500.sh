#!/bin/bash
# Precision study, stage 2 (written by scripts/prec/make_arm_slot.py 820_prec_loo_code1500 code1500 p8 45 loo): set "loo"
# on the prompt code1500: 13 arms, one process each, final residual dumped. Not a timing.
# <= 10 min. DRY=1: environment only.
set -u
export OMP_NUM_THREADS=8
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
X=/home/shi3z/git/housho-ext/muse-study
P=$X/ref/prec
IDS=$P/prompts/code1500.ids.txt
BIN=$P/bin/muse_diag_dump.p8
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,clocks_throttle_reasons.active,memory.used --format=csv,noheader"
[ -x $BIN ] && [ -r $M ] && [ -r $IDS ] || { echo "missing file"; exit 3; }
run() { # output name, environment...
    local n=$1; shift
    if [ -n "${DRY:-}" ]; then echo "dry: $n env $*"; env "$@" true || echo "BAD ENV"; return; fi
    mkdir -p $P/runs/code1500/$n || exit 3
    env "$@" nice -n 10 timeout 45 $BIN $M $IDS $P/runs/code1500/$n --dump --layers 51 > $P/runs/code1500/$n.log 2>&1
    echo "EXIT $n $? $(grep -c 'MUSE_DIAG_DUMP DONE' $P/runs/code1500/$n.log) $(grep -m1 -o 'K/V of [0-9]* layers' $P/runs/code1500/$n.log)"
}
[ -n "${DRY:-}" ] || { echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN; }
run loo_g00 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all,-all@0-3,head HOUSHO_MUSE_KV_LO=4-51
run loo_g01 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all,-all@4-7,head HOUSHO_MUSE_KV_LO=0-3+8-51
run loo_g02 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all,-all@8-11,head HOUSHO_MUSE_KV_LO=0-7+12-51
run loo_g03 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all,-all@12-15,head HOUSHO_MUSE_KV_LO=0-11+16-51
run loo_g04 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all,-all@16-19,head HOUSHO_MUSE_KV_LO=0-15+20-51
run loo_g05 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all,-all@20-23,head HOUSHO_MUSE_KV_LO=0-19+24-51
run loo_g06 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all,-all@24-27,head HOUSHO_MUSE_KV_LO=0-23+28-51
run loo_g07 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all,-all@28-31,head HOUSHO_MUSE_KV_LO=0-27+32-51
run loo_g08 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all,-all@32-35,head HOUSHO_MUSE_KV_LO=0-31+36-51
run loo_g09 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all,-all@36-39,head HOUSHO_MUSE_KV_LO=0-35+40-51
run loo_g10 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all,-all@40-43,head HOUSHO_MUSE_KV_LO=0-39+44-51
run loo_g11 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all,-all@44-47,head HOUSHO_MUSE_KV_LO=0-43+48-51
run loo_g12 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all,-all@48-51,head HOUSHO_MUSE_KV_LO=0-47
[ -n "${DRY:-}" ] || echo "end $(date -Is) gpu $($Q)"
