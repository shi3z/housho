#!/bin/bash
# Precision study, stage 2 (written by scripts/prec/make_arm_slot.py 841_prec_sets_b p9 70 long2675:file:scripts/prec/arms/depth.txt ja3100:file:scripts/prec/arms/depth.txt gen615:file:scripts/prec/arms/depth.txt doc8700:file:scripts/prec/arms/depth.txt agent4200:cls): arm sets
# long2675:file:scripts/prec/arms/depth.txt, ja3100:file:scripts/prec/arms/depth.txt, gen615:file:scripts/prec/arms/depth.txt, doc8700:file:scripts/prec/arms/depth.txt, agent4200:cls; one process per arm (tests/muse_diag_dump), final residual dumped.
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
    env "$@" nice -n 10 timeout 70 $BIN $M $ids $P/runs/$pr/$n --dump --layers 51 > $P/runs/$pr/$n.log 2>&1
    echo "EXIT $pr/$n $? $(grep -c 'MUSE_DIAG_DUMP DONE' $P/runs/$pr/$n.log)"
}
[ -n "${DRY:-}" ] || { echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN; }
run long2675 $X/ref/long2675.hf_ids.txt d_lo16 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-15,head HOUSHO_MUSE_KV_LO=0-15
run long2675 $X/ref/long2675.hf_ids.txt d_lo20 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-19,head HOUSHO_MUSE_KV_LO=0-19
run long2675 $X/ref/long2675.hf_ids.txt d_lo24 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-23,head HOUSHO_MUSE_KV_LO=0-23
run long2675 $X/ref/long2675.hf_ids.txt d_lo28 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO=0-27
run long2675 $X/ref/long2675.hf_ids.txt d_lo32 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-31,head HOUSHO_MUSE_KV_LO=0-31
run long2675 $X/ref/long2675.hf_ids.txt d_i16_all HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_KV_I16=all
run long2675 $X/ref/long2675.hf_ids.txt d_i16_sp24 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-23,head HOUSHO_MUSE_KV_I16=all
run long2675 $X/ref/long2675.hf_ids.txt d_i16_sp32 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-31,head HOUSHO_MUSE_KV_I16=all
run long2675 $X/ref/long2675.hf_ids.txt d_mix24 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-23,head HOUSHO_MUSE_KV_LO=0+1+2+4+5+6+8+9+10+12+13+14+16+17+18+20+21+22 HOUSHO_MUSE_KV_I16=3+7+11+15+19+23+24-51
run long2675 $X/ref/long2675.hf_ids.txt d_mix32 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-31,head HOUSHO_MUSE_KV_LO=0+1+2+4+5+6+8+9+10+12+13+14+16+17+18+20+21+22+24+25+26+28+29+30 HOUSHO_MUSE_KV_I16=3+7+11+15+19+23+27+31+32-51
run long2675 $X/ref/long2675.hf_ids.txt d_i16_only HOUSHO_MUSE_KV_I16=all
run ja3100 $P/prompts/ja3100.ids.txt d_lo16 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-15,head HOUSHO_MUSE_KV_LO=0-15
run ja3100 $P/prompts/ja3100.ids.txt d_lo20 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-19,head HOUSHO_MUSE_KV_LO=0-19
run ja3100 $P/prompts/ja3100.ids.txt d_lo24 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-23,head HOUSHO_MUSE_KV_LO=0-23
run ja3100 $P/prompts/ja3100.ids.txt d_lo28 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO=0-27
run ja3100 $P/prompts/ja3100.ids.txt d_lo32 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-31,head HOUSHO_MUSE_KV_LO=0-31
run ja3100 $P/prompts/ja3100.ids.txt d_i16_all HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_KV_I16=all
run ja3100 $P/prompts/ja3100.ids.txt d_i16_sp24 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-23,head HOUSHO_MUSE_KV_I16=all
run ja3100 $P/prompts/ja3100.ids.txt d_i16_sp32 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-31,head HOUSHO_MUSE_KV_I16=all
run ja3100 $P/prompts/ja3100.ids.txt d_mix24 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-23,head HOUSHO_MUSE_KV_LO=0+1+2+4+5+6+8+9+10+12+13+14+16+17+18+20+21+22 HOUSHO_MUSE_KV_I16=3+7+11+15+19+23+24-51
run ja3100 $P/prompts/ja3100.ids.txt d_mix32 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-31,head HOUSHO_MUSE_KV_LO=0+1+2+4+5+6+8+9+10+12+13+14+16+17+18+20+21+22+24+25+26+28+29+30 HOUSHO_MUSE_KV_I16=3+7+11+15+19+23+27+31+32-51
run ja3100 $P/prompts/ja3100.ids.txt d_i16_only HOUSHO_MUSE_KV_I16=all
run gen615 $P/prompts/gen615.ids.txt d_lo16 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-15,head HOUSHO_MUSE_KV_LO=0-15
run gen615 $P/prompts/gen615.ids.txt d_lo20 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-19,head HOUSHO_MUSE_KV_LO=0-19
run gen615 $P/prompts/gen615.ids.txt d_lo24 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-23,head HOUSHO_MUSE_KV_LO=0-23
run gen615 $P/prompts/gen615.ids.txt d_lo28 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO=0-27
run gen615 $P/prompts/gen615.ids.txt d_lo32 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-31,head HOUSHO_MUSE_KV_LO=0-31
run gen615 $P/prompts/gen615.ids.txt d_i16_all HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_KV_I16=all
run gen615 $P/prompts/gen615.ids.txt d_i16_sp24 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-23,head HOUSHO_MUSE_KV_I16=all
run gen615 $P/prompts/gen615.ids.txt d_i16_sp32 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-31,head HOUSHO_MUSE_KV_I16=all
run gen615 $P/prompts/gen615.ids.txt d_mix24 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-23,head HOUSHO_MUSE_KV_LO=0+1+2+4+5+6+8+9+10+12+13+14+16+17+18+20+21+22 HOUSHO_MUSE_KV_I16=3+7+11+15+19+23+24-51
run gen615 $P/prompts/gen615.ids.txt d_mix32 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-31,head HOUSHO_MUSE_KV_LO=0+1+2+4+5+6+8+9+10+12+13+14+16+17+18+20+21+22+24+25+26+28+29+30 HOUSHO_MUSE_KV_I16=3+7+11+15+19+23+27+31+32-51
run gen615 $P/prompts/gen615.ids.txt d_i16_only HOUSHO_MUSE_KV_I16=all
run doc8700 $P/prompts/doc8700.ids.txt d_lo16 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-15,head HOUSHO_MUSE_KV_LO=0-15
run doc8700 $P/prompts/doc8700.ids.txt d_lo20 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-19,head HOUSHO_MUSE_KV_LO=0-19
run doc8700 $P/prompts/doc8700.ids.txt d_lo24 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-23,head HOUSHO_MUSE_KV_LO=0-23
run doc8700 $P/prompts/doc8700.ids.txt d_lo28 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO=0-27
run doc8700 $P/prompts/doc8700.ids.txt d_lo32 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-31,head HOUSHO_MUSE_KV_LO=0-31
run doc8700 $P/prompts/doc8700.ids.txt d_i16_all HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_KV_I16=all
run doc8700 $P/prompts/doc8700.ids.txt d_i16_sp24 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-23,head HOUSHO_MUSE_KV_I16=all
run doc8700 $P/prompts/doc8700.ids.txt d_i16_sp32 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-31,head HOUSHO_MUSE_KV_I16=all
run doc8700 $P/prompts/doc8700.ids.txt d_mix24 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-23,head HOUSHO_MUSE_KV_LO=0+1+2+4+5+6+8+9+10+12+13+14+16+17+18+20+21+22 HOUSHO_MUSE_KV_I16=3+7+11+15+19+23+24-51
run doc8700 $P/prompts/doc8700.ids.txt d_mix32 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-31,head HOUSHO_MUSE_KV_LO=0+1+2+4+5+6+8+9+10+12+13+14+16+17+18+20+21+22+24+25+26+28+29+30 HOUSHO_MUSE_KV_I16=3+7+11+15+19+23+27+31+32-51
run doc8700 $P/prompts/doc8700.ids.txt d_i16_only HOUSHO_MUSE_KV_I16=all
run agent4200 $P/prompts/agent4200.ids.txt c_attn HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=q,k,v,gate,o HOUSHO_MUSE_KV_LO=all
run agent4200 $P/prompts/agent4200.ids.txt c_ffn HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=fgate,fup,fdown,head HOUSHO_MUSE_KV_LO=all
run agent4200 $P/prompts/agent4200.ids.txt c_qkv HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=q,k,v HOUSHO_MUSE_KV_LO=all
run agent4200 $P/prompts/agent4200.ids.txt c_kv HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=k,v HOUSHO_MUSE_KV_LO=all
run agent4200 $P/prompts/agent4200.ids.txt c_lo_local HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_KV_LO=0-2+4-6+8-10+12-14+16-18+20-22+24-26+28-30+32-34+36-38+40-42+44-46+48-50
run agent4200 $P/prompts/agent4200.ids.txt c_lo_global HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_KV_LO=3+7+11+15+19+23+27+31+35+39+43+47+51
run agent4200 $P/prompts/agent4200.ids.txt c_lo_k HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_KV_LO=all HOUSHO_MUSE_KV_LO_TERMS=k
run agent4200 $P/prompts/agent4200.ids.txt c_lo_v HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_KV_LO=all HOUSHO_MUSE_KV_LO_TERMS=v
run agent4200 $P/prompts/agent4200.ids.txt c_sp_local HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-2+4-6+8-10+12-14+16-18+20-22+24-26+28-30+32-34+36-38+40-42+44-46+48-50,head HOUSHO_MUSE_KV_LO=all
run agent4200 $P/prompts/agent4200.ids.txt c_sp_global HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@3+7+11+15+19+23+27+31+35+39+43+47+51,head HOUSHO_MUSE_KV_LO=all
run agent4200 $P/prompts/agent4200.ids.txt c_0-39 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-39,head HOUSHO_MUSE_KV_LO=0-39
run agent4200 $P/prompts/agent4200.ids.txt c_0-31 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-31,head HOUSHO_MUSE_KV_LO=0-31
run agent4200 $P/prompts/agent4200.ids.txt c_8-39 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@8-39,head HOUSHO_MUSE_KV_LO=8-39
[ -n "${DRY:-}" ] || echo "end $(date -Is) gpu $($Q)"
