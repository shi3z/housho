#!/bin/bash
# Precision study, stage 2 (written by scripts/prec/make_arm_slot.py 844_prec_sets_c p9 70 code1500:file:scripts/prec/arms/extra.txt agent4200:file:scripts/prec/arms/extra.txt long2675:file:scripts/prec/arms/extra.txt ja3100:file:scripts/prec/arms/extra.txt gen615:file:scripts/prec/arms/extra.txt doc8700:file:scripts/prec/arms/extra.txt): arm sets
# code1500:file:scripts/prec/arms/extra.txt, agent4200:file:scripts/prec/arms/extra.txt, long2675:file:scripts/prec/arms/extra.txt, ja3100:file:scripts/prec/arms/extra.txt, gen615:file:scripts/prec/arms/extra.txt, doc8700:file:scripts/prec/arms/extra.txt; one process per arm (tests/muse_diag_dump), final residual dumped.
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
run code1500 $P/prompts/code1500.ids.txt d_mix20 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-19,head HOUSHO_MUSE_KV_LO=0+1+2+4+5+6+8+9+10+12+13+14+16+17+18 HOUSHO_MUSE_KV_I16=3+7+11+15+19+20-51
run code1500 $P/prompts/code1500.ids.txt d_mix28 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO=0+1+2+4+5+6+8+9+10+12+13+14+16+17+18+20+21+22+24+25+26 HOUSHO_MUSE_KV_I16=3+7+11+15+19+23+27+28-51
run code1500 $P/prompts/code1500.ids.txt d_i16_sp20 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-19,head HOUSHO_MUSE_KV_I16=all
run agent4200 $P/prompts/agent4200.ids.txt d_mix20 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-19,head HOUSHO_MUSE_KV_LO=0+1+2+4+5+6+8+9+10+12+13+14+16+17+18 HOUSHO_MUSE_KV_I16=3+7+11+15+19+20-51
run agent4200 $P/prompts/agent4200.ids.txt d_mix28 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO=0+1+2+4+5+6+8+9+10+12+13+14+16+17+18+20+21+22+24+25+26 HOUSHO_MUSE_KV_I16=3+7+11+15+19+23+27+28-51
run agent4200 $P/prompts/agent4200.ids.txt d_i16_sp20 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-19,head HOUSHO_MUSE_KV_I16=all
run long2675 $X/ref/long2675.hf_ids.txt d_mix20 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-19,head HOUSHO_MUSE_KV_LO=0+1+2+4+5+6+8+9+10+12+13+14+16+17+18 HOUSHO_MUSE_KV_I16=3+7+11+15+19+20-51
run long2675 $X/ref/long2675.hf_ids.txt d_mix28 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO=0+1+2+4+5+6+8+9+10+12+13+14+16+17+18+20+21+22+24+25+26 HOUSHO_MUSE_KV_I16=3+7+11+15+19+23+27+28-51
run long2675 $X/ref/long2675.hf_ids.txt d_i16_sp20 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-19,head HOUSHO_MUSE_KV_I16=all
run ja3100 $P/prompts/ja3100.ids.txt d_mix20 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-19,head HOUSHO_MUSE_KV_LO=0+1+2+4+5+6+8+9+10+12+13+14+16+17+18 HOUSHO_MUSE_KV_I16=3+7+11+15+19+20-51
run ja3100 $P/prompts/ja3100.ids.txt d_mix28 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO=0+1+2+4+5+6+8+9+10+12+13+14+16+17+18+20+21+22+24+25+26 HOUSHO_MUSE_KV_I16=3+7+11+15+19+23+27+28-51
run ja3100 $P/prompts/ja3100.ids.txt d_i16_sp20 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-19,head HOUSHO_MUSE_KV_I16=all
run gen615 $P/prompts/gen615.ids.txt d_mix20 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-19,head HOUSHO_MUSE_KV_LO=0+1+2+4+5+6+8+9+10+12+13+14+16+17+18 HOUSHO_MUSE_KV_I16=3+7+11+15+19+20-51
run gen615 $P/prompts/gen615.ids.txt d_mix28 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO=0+1+2+4+5+6+8+9+10+12+13+14+16+17+18+20+21+22+24+25+26 HOUSHO_MUSE_KV_I16=3+7+11+15+19+23+27+28-51
run gen615 $P/prompts/gen615.ids.txt d_i16_sp20 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-19,head HOUSHO_MUSE_KV_I16=all
run doc8700 $P/prompts/doc8700.ids.txt d_mix20 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-19,head HOUSHO_MUSE_KV_LO=0+1+2+4+5+6+8+9+10+12+13+14+16+17+18 HOUSHO_MUSE_KV_I16=3+7+11+15+19+20-51
run doc8700 $P/prompts/doc8700.ids.txt d_mix28 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO=0+1+2+4+5+6+8+9+10+12+13+14+16+17+18+20+21+22+24+25+26 HOUSHO_MUSE_KV_I16=3+7+11+15+19+23+27+28-51
run doc8700 $P/prompts/doc8700.ids.txt d_i16_sp20 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-19,head HOUSHO_MUSE_KV_I16=all
[ -n "${DRY:-}" ] || echo "end $(date -Is) gpu $($Q)"
