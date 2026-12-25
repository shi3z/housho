#!/bin/bash
# Precision study, stage 2 (written by scripts/prec/make_arm_slot.py 851_prec_lo8_prompts p10 70 code1500:file:scripts/prec/arms/lo8.txt agent4200:file:scripts/prec/arms/lo8.txt ja3100:file:scripts/prec/arms/lo8.txt doc8700:file:scripts/prec/arms/lo8.txt gen615:file:scripts/prec/arms/lo8.txt long2675:file:scripts/prec/arms/lo8.txt): arm sets
# code1500:file:scripts/prec/arms/lo8.txt, agent4200:file:scripts/prec/arms/lo8.txt, ja3100:file:scripts/prec/arms/lo8.txt, doc8700:file:scripts/prec/arms/lo8.txt, gen615:file:scripts/prec/arms/lo8.txt, long2675:file:scripts/prec/arms/lo8.txt; one process per arm (tests/muse_diag_dump), final residual dumped.
# Not a timing. Arms that would start after 13 min are skipped (listed). DRY=1: environment only.
set -u
export OMP_NUM_THREADS=8
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
X=/home/shi3z/git/housho-ext/muse-study
P=$X/ref/prec
BIN=$P/bin/muse_diag_dump.p10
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
run code1500 $P/prompts/code1500.ids.txt d_lo8_24 HOUSHO_MUSE_TC_SPLIT_FORM=lo8 HOUSHO_MUSE_TC_SPLIT=all@0-23,head HOUSHO_MUSE_KV_LO=0-23
run code1500 $P/prompts/code1500.ids.txt d_lo8_28 HOUSHO_MUSE_TC_SPLIT_FORM=lo8 HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO=0-27
run code1500 $P/prompts/code1500.ids.txt lo8_all HOUSHO_MUSE_TC_SPLIT_FORM=lo8 HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_KV_LO=all
run agent4200 $P/prompts/agent4200.ids.txt d_lo8_24 HOUSHO_MUSE_TC_SPLIT_FORM=lo8 HOUSHO_MUSE_TC_SPLIT=all@0-23,head HOUSHO_MUSE_KV_LO=0-23
run agent4200 $P/prompts/agent4200.ids.txt d_lo8_28 HOUSHO_MUSE_TC_SPLIT_FORM=lo8 HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO=0-27
run agent4200 $P/prompts/agent4200.ids.txt lo8_all HOUSHO_MUSE_TC_SPLIT_FORM=lo8 HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_KV_LO=all
run ja3100 $P/prompts/ja3100.ids.txt d_lo8_24 HOUSHO_MUSE_TC_SPLIT_FORM=lo8 HOUSHO_MUSE_TC_SPLIT=all@0-23,head HOUSHO_MUSE_KV_LO=0-23
run ja3100 $P/prompts/ja3100.ids.txt d_lo8_28 HOUSHO_MUSE_TC_SPLIT_FORM=lo8 HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO=0-27
run ja3100 $P/prompts/ja3100.ids.txt lo8_all HOUSHO_MUSE_TC_SPLIT_FORM=lo8 HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_KV_LO=all
run doc8700 $P/prompts/doc8700.ids.txt d_lo8_24 HOUSHO_MUSE_TC_SPLIT_FORM=lo8 HOUSHO_MUSE_TC_SPLIT=all@0-23,head HOUSHO_MUSE_KV_LO=0-23
run doc8700 $P/prompts/doc8700.ids.txt d_lo8_28 HOUSHO_MUSE_TC_SPLIT_FORM=lo8 HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO=0-27
run doc8700 $P/prompts/doc8700.ids.txt lo8_all HOUSHO_MUSE_TC_SPLIT_FORM=lo8 HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_KV_LO=all
run gen615 $P/prompts/gen615.ids.txt d_lo8_24 HOUSHO_MUSE_TC_SPLIT_FORM=lo8 HOUSHO_MUSE_TC_SPLIT=all@0-23,head HOUSHO_MUSE_KV_LO=0-23
run gen615 $P/prompts/gen615.ids.txt d_lo8_28 HOUSHO_MUSE_TC_SPLIT_FORM=lo8 HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO=0-27
run gen615 $P/prompts/gen615.ids.txt lo8_all HOUSHO_MUSE_TC_SPLIT_FORM=lo8 HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_KV_LO=all
run long2675 $X/ref/long2675.hf_ids.txt d_lo8_24 HOUSHO_MUSE_TC_SPLIT_FORM=lo8 HOUSHO_MUSE_TC_SPLIT=all@0-23,head HOUSHO_MUSE_KV_LO=0-23
run long2675 $X/ref/long2675.hf_ids.txt d_lo8_28 HOUSHO_MUSE_TC_SPLIT_FORM=lo8 HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO=0-27
run long2675 $X/ref/long2675.hf_ids.txt lo8_all HOUSHO_MUSE_TC_SPLIT_FORM=lo8 HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_KV_LO=all
[ -n "${DRY:-}" ] || echo "end $(date -Is) gpu $($Q)"
