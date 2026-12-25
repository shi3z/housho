#!/bin/bash
# Precision study, stage 2 (written by scripts/prec/make_arm_slot.py 840_prec_sets_a p9 45 code1500:kvloo code1500:linloo code1500:file:scripts/prec/arms/depth.txt code1500:file:scripts/prec/arms/sep.txt agent4200:file:scripts/prec/arms/sep.txt agent4200:file:scripts/prec/arms/depth.txt): arm sets
# code1500:kvloo, code1500:linloo, code1500:file:scripts/prec/arms/depth.txt, code1500:file:scripts/prec/arms/sep.txt, agent4200:file:scripts/prec/arms/sep.txt, agent4200:file:scripts/prec/arms/depth.txt; one process per arm (tests/muse_diag_dump), final residual dumped.
# Not a timing. Arms that would start after 13 min are skipped (listed). DRY=1: environment only.
set -u
export OMP_NUM_THREADS=8
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
X=/home/shi3z/git/housho-ext/muse-study
P=$X/ref/prec
BIN=$P/bin/muse_diag_dump.p9
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,clocks_throttle_reasons.active,memory.used --format=csv,noheader"
[ -x $BIN ] && [ -r $M ] || { echo "missing file"; exit 3; }
T0=$(date +%s)
run() { # prompt, ids file, output name, environment...
    local pr=$1 ids=$2 n=$3; shift 3
    if [ -n "${DRY:-}" ]; then [ -r $ids ] || echo "MISSING $ids"; echo "dry: $pr/$n env $*"; env "$@" true || echo "BAD ENV"; return; fi
    if [ $(( $(date +%s) - T0 )) -gt 780 ]; then echo "SKIPPED $pr/$n (time)"; return; fi
    mkdir -p $P/runs/$pr/$n || exit 3
    env "$@" nice -n 10 timeout 45 $BIN $M $ids $P/runs/$pr/$n --dump --layers 51 > $P/runs/$pr/$n.log 2>&1
    echo "EXIT $pr/$n $? $(grep -c 'MUSE_DIAG_DUMP DONE' $P/runs/$pr/$n.log)"
}
[ -n "${DRY:-}" ] || { echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN; }
run code1500 $P/prompts/code1500.ids.txt kvloo_g00 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_KV_I16=0-3 HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_KV_LO=4-51
run code1500 $P/prompts/code1500.ids.txt kvloo_g01 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_KV_I16=4-7 HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_KV_LO=0-3+8-51
run code1500 $P/prompts/code1500.ids.txt kvloo_g02 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_KV_I16=8-11 HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_KV_LO=0-7+12-51
run code1500 $P/prompts/code1500.ids.txt kvloo_g03 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_KV_I16=12-15 HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_KV_LO=0-11+16-51
run code1500 $P/prompts/code1500.ids.txt kvloo_g04 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_KV_I16=16-19 HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_KV_LO=0-15+20-51
run code1500 $P/prompts/code1500.ids.txt kvloo_g05 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_KV_I16=20-23 HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_KV_LO=0-19+24-51
run code1500 $P/prompts/code1500.ids.txt kvloo_g06 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_KV_I16=24-27 HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_KV_LO=0-23+28-51
run code1500 $P/prompts/code1500.ids.txt kvloo_g07 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_KV_I16=28-31 HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_KV_LO=0-27+32-51
run code1500 $P/prompts/code1500.ids.txt kvloo_g08 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_KV_I16=32-35 HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_KV_LO=0-31+36-51
run code1500 $P/prompts/code1500.ids.txt kvloo_g09 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_KV_I16=36-39 HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_KV_LO=0-35+40-51
run code1500 $P/prompts/code1500.ids.txt kvloo_g10 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_KV_I16=40-43 HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_KV_LO=0-39+44-51
run code1500 $P/prompts/code1500.ids.txt kvloo_g11 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_KV_I16=44-47 HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_KV_LO=0-43+48-51
run code1500 $P/prompts/code1500.ids.txt kvloo_g12 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_KV_I16=48-51 HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_KV_LO=0-47
run code1500 $P/prompts/code1500.ids.txt linloo_g00 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all,-all@0-3,head HOUSHO_MUSE_KV_LO=all
run code1500 $P/prompts/code1500.ids.txt linloo_g01 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all,-all@4-7,head HOUSHO_MUSE_KV_LO=all
run code1500 $P/prompts/code1500.ids.txt linloo_g02 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all,-all@8-11,head HOUSHO_MUSE_KV_LO=all
run code1500 $P/prompts/code1500.ids.txt linloo_g03 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all,-all@12-15,head HOUSHO_MUSE_KV_LO=all
run code1500 $P/prompts/code1500.ids.txt linloo_g04 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all,-all@16-19,head HOUSHO_MUSE_KV_LO=all
run code1500 $P/prompts/code1500.ids.txt linloo_g05 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all,-all@20-23,head HOUSHO_MUSE_KV_LO=all
run code1500 $P/prompts/code1500.ids.txt linloo_g06 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all,-all@24-27,head HOUSHO_MUSE_KV_LO=all
run code1500 $P/prompts/code1500.ids.txt linloo_g07 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all,-all@28-31,head HOUSHO_MUSE_KV_LO=all
run code1500 $P/prompts/code1500.ids.txt linloo_g08 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all,-all@32-35,head HOUSHO_MUSE_KV_LO=all
run code1500 $P/prompts/code1500.ids.txt linloo_g09 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all,-all@36-39,head HOUSHO_MUSE_KV_LO=all
run code1500 $P/prompts/code1500.ids.txt linloo_g10 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all,-all@40-43,head HOUSHO_MUSE_KV_LO=all
run code1500 $P/prompts/code1500.ids.txt linloo_g11 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all,-all@44-47,head HOUSHO_MUSE_KV_LO=all
run code1500 $P/prompts/code1500.ids.txt linloo_g12 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all,-all@48-51,head HOUSHO_MUSE_KV_LO=all
run code1500 $P/prompts/code1500.ids.txt d_lo16 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-15,head HOUSHO_MUSE_KV_LO=0-15
run code1500 $P/prompts/code1500.ids.txt d_lo20 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-19,head HOUSHO_MUSE_KV_LO=0-19
run code1500 $P/prompts/code1500.ids.txt d_lo24 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-23,head HOUSHO_MUSE_KV_LO=0-23
run code1500 $P/prompts/code1500.ids.txt d_lo28 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO=0-27
run code1500 $P/prompts/code1500.ids.txt d_lo32 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-31,head HOUSHO_MUSE_KV_LO=0-31
run code1500 $P/prompts/code1500.ids.txt d_i16_all HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_KV_I16=all
run code1500 $P/prompts/code1500.ids.txt d_i16_sp24 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-23,head HOUSHO_MUSE_KV_I16=all
run code1500 $P/prompts/code1500.ids.txt d_i16_sp32 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-31,head HOUSHO_MUSE_KV_I16=all
run code1500 $P/prompts/code1500.ids.txt d_mix24 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-23,head HOUSHO_MUSE_KV_LO=0+1+2+4+5+6+8+9+10+12+13+14+16+17+18+20+21+22 HOUSHO_MUSE_KV_I16=3+7+11+15+19+23+24-51
run code1500 $P/prompts/code1500.ids.txt d_mix32 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-31,head HOUSHO_MUSE_KV_LO=0+1+2+4+5+6+8+9+10+12+13+14+16+17+18+20+21+22+24+25+26+28+29+30 HOUSHO_MUSE_KV_I16=3+7+11+15+19+23+27+31+32-51
run code1500 $P/prompts/code1500.ids.txt d_i16_only HOUSHO_MUSE_KV_I16=all
run code1500 $P/prompts/code1500.ids.txt sep_attn_tc HOUSHO_MUSE_ATTN=tc
run code1500 $P/prompts/code1500.ids.txt sep_k HOUSHO_MUSE_KV_LO=all HOUSHO_MUSE_KV_LO_TERMS=k
run code1500 $P/prompts/code1500.ids.txt sep_v HOUSHO_MUSE_KV_LO=all HOUSHO_MUSE_KV_LO_TERMS=v
run code1500 $P/prompts/code1500.ids.txt sep_kv HOUSHO_MUSE_KV_LO=all
run code1500 $P/prompts/code1500.ids.txt sep_lin HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_TC_SPLIT_FORM=joined
run code1500 $P/prompts/code1500.ids.txt sep_lin_k HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_KV_LO=all HOUSHO_MUSE_KV_LO_TERMS=k
run code1500 $P/prompts/code1500.ids.txt sep_lin_v HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_KV_LO=all HOUSHO_MUSE_KV_LO_TERMS=v
run agent4200 $P/prompts/agent4200.ids.txt sep_attn_tc HOUSHO_MUSE_ATTN=tc
run agent4200 $P/prompts/agent4200.ids.txt sep_k HOUSHO_MUSE_KV_LO=all HOUSHO_MUSE_KV_LO_TERMS=k
run agent4200 $P/prompts/agent4200.ids.txt sep_v HOUSHO_MUSE_KV_LO=all HOUSHO_MUSE_KV_LO_TERMS=v
run agent4200 $P/prompts/agent4200.ids.txt sep_kv HOUSHO_MUSE_KV_LO=all
run agent4200 $P/prompts/agent4200.ids.txt sep_lin HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_TC_SPLIT_FORM=joined
run agent4200 $P/prompts/agent4200.ids.txt sep_lin_k HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_KV_LO=all HOUSHO_MUSE_KV_LO_TERMS=k
run agent4200 $P/prompts/agent4200.ids.txt sep_lin_v HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_KV_LO=all HOUSHO_MUSE_KV_LO_TERMS=v
run agent4200 $P/prompts/agent4200.ids.txt d_lo16 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-15,head HOUSHO_MUSE_KV_LO=0-15
run agent4200 $P/prompts/agent4200.ids.txt d_lo20 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-19,head HOUSHO_MUSE_KV_LO=0-19
run agent4200 $P/prompts/agent4200.ids.txt d_lo24 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-23,head HOUSHO_MUSE_KV_LO=0-23
run agent4200 $P/prompts/agent4200.ids.txt d_lo28 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO=0-27
run agent4200 $P/prompts/agent4200.ids.txt d_lo32 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-31,head HOUSHO_MUSE_KV_LO=0-31
run agent4200 $P/prompts/agent4200.ids.txt d_i16_all HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_KV_I16=all
run agent4200 $P/prompts/agent4200.ids.txt d_i16_sp24 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-23,head HOUSHO_MUSE_KV_I16=all
run agent4200 $P/prompts/agent4200.ids.txt d_i16_sp32 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-31,head HOUSHO_MUSE_KV_I16=all
run agent4200 $P/prompts/agent4200.ids.txt d_mix24 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-23,head HOUSHO_MUSE_KV_LO=0+1+2+4+5+6+8+9+10+12+13+14+16+17+18+20+21+22 HOUSHO_MUSE_KV_I16=3+7+11+15+19+23+24-51
run agent4200 $P/prompts/agent4200.ids.txt d_mix32 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-31,head HOUSHO_MUSE_KV_LO=0+1+2+4+5+6+8+9+10+12+13+14+16+17+18+20+21+22+24+25+26+28+29+30 HOUSHO_MUSE_KV_I16=3+7+11+15+19+23+27+31+32-51
run agent4200 $P/prompts/agent4200.ids.txt d_i16_only HOUSHO_MUSE_KV_I16=all
[ -n "${DRY:-}" ] || echo "end $(date -Is) gpu $($Q)"
