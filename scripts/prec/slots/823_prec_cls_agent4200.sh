#!/bin/bash
# Precision study, stage 2 (written by scripts/prec/make_arm_slot.py 823_prec_cls_agent4200 agent4200 p8 60 cls): set "cls"
# on the prompt agent4200: 13 arms, one process each, final residual dumped. Not a timing.
# <= 14 min. DRY=1: environment only.
set -u
export OMP_NUM_THREADS=8
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
X=/home/shi3z/git/housho-ext/muse-study
P=$X/ref/prec
IDS=$P/prompts/agent4200.ids.txt
BIN=$P/bin/muse_diag_dump.p8
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,clocks_throttle_reasons.active,memory.used --format=csv,noheader"
[ -x $BIN ] && [ -r $M ] && [ -r $IDS ] || { echo "missing file"; exit 3; }
run() { # output name, environment...
    local n=$1; shift
    if [ -n "${DRY:-}" ]; then echo "dry: $n env $*"; env "$@" true || echo "BAD ENV"; return; fi
    mkdir -p $P/runs/agent4200/$n || exit 3
    env "$@" nice -n 10 timeout 60 $BIN $M $IDS $P/runs/agent4200/$n --dump --layers 51 > $P/runs/agent4200/$n.log 2>&1
    echo "EXIT $n $? $(grep -c 'MUSE_DIAG_DUMP DONE' $P/runs/agent4200/$n.log) $(grep -m1 -o 'K/V of [0-9]* layers' $P/runs/agent4200/$n.log)"
}
[ -n "${DRY:-}" ] || { echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN; }
run c_attn HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=q,k,v,gate,o HOUSHO_MUSE_KV_LO=all
run c_ffn HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=fgate,fup,fdown,head HOUSHO_MUSE_KV_LO=all
run c_qkv HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=q,k,v HOUSHO_MUSE_KV_LO=all
run c_kv HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=k,v HOUSHO_MUSE_KV_LO=all
run c_lo_local HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_KV_LO=0-2+4-6+8-10+12-14+16-18+20-22+24-26+28-30+32-34+36-38+40-42+44-46+48-50
run c_lo_global HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_KV_LO=3+7+11+15+19+23+27+31+35+39+43+47+51
run c_lo_k HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_KV_LO=all HOUSHO_MUSE_KV_LO_TERMS=k
run c_lo_v HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_KV_LO=all HOUSHO_MUSE_KV_LO_TERMS=v
run c_sp_local HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-2+4-6+8-10+12-14+16-18+20-22+24-26+28-30+32-34+36-38+40-42+44-46+48-50,head HOUSHO_MUSE_KV_LO=all
run c_sp_global HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@3+7+11+15+19+23+27+31+35+39+43+47+51,head HOUSHO_MUSE_KV_LO=all
run c_0-39 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-39,head HOUSHO_MUSE_KV_LO=0-39
run c_0-31 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-31,head HOUSHO_MUSE_KV_LO=0-31
run c_8-39 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@8-39,head HOUSHO_MUSE_KV_LO=8-39
[ -n "${DRY:-}" ] || echo "end $(date -Is) gpu $($Q)"
