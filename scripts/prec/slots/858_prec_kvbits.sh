#!/bin/bash
# Precision study, stage 2 (written by scripts/prec/make_arm_slot.py 858_prec_kvbits p14 60 agent4200:file:scripts/prec/arms/kvbits.txt code1500:file:scripts/prec/arms/kvbits.txt ja3100:file:scripts/prec/arms/kvbits.txt doc8700:file:scripts/prec/arms/kvbits.txt long2675:file:scripts/prec/arms/kvbits.txt gen615:file:scripts/prec/arms/kvbits.txt): arm sets
# agent4200:file:scripts/prec/arms/kvbits.txt, code1500:file:scripts/prec/arms/kvbits.txt, ja3100:file:scripts/prec/arms/kvbits.txt, doc8700:file:scripts/prec/arms/kvbits.txt, long2675:file:scripts/prec/arms/kvbits.txt, gen615:file:scripts/prec/arms/kvbits.txt; one process per arm (tests/muse_diag_dump), final residual dumped.
# Not a timing. Arms that would start after 13 min are skipped (listed). DRY=1: environment only.
set -u
export OMP_NUM_THREADS=8
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
X=/home/shi3z/git/housho-ext/muse-study
P=$X/ref/prec
BIN=$P/bin/muse_diag_dump.p14
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,clocks_throttle_reasons.active,memory.used --format=csv,noheader"
[ -x $BIN ] && [ -r $M ] || { echo "missing file"; exit 3; }
T0=$(date +%s)
run() { # prompt, ids file, output name, environment...
    local pr=$1 ids=$2 n=$3; shift 3
    if [ -n "${DRY:-}" ]; then [ -r $ids ] || echo "MISSING $ids"; echo "dry: $pr/$n env $*"; env "$@" true || echo "BAD ENV"; return; fi
    if [ $(( $(date +%s) - T0 )) -gt 780 ]; then echo "SKIPPED $pr/$n (time)"; return; fi
    mkdir -p $P/runs/$pr/$n || exit 3
    env "$@" nice -n 10 timeout 60 $BIN $M $ids $P/runs/$pr/$n --dump --layers 51 > $P/runs/$pr/$n.log 2>&1
    echo "EXIT $pr/$n $? $(grep -c 'MUSE_DIAG_DUMP DONE' $P/runs/$pr/$n.log)"
}
[ -n "${DRY:-}" ] || { echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN; }
run agent4200 $P/prompts/agent4200.ids.txt kb_8888 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO8=0-27 HOUSHO_MUSE_KV_LO8_BITS=8,8,8,8
run agent4200 $P/prompts/agent4200.ids.txt kb_6666 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO8=0-27 HOUSHO_MUSE_KV_LO8_BITS=6,6,6,6
run agent4200 $P/prompts/agent4200.ids.txt kb_4444 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO8=0-27 HOUSHO_MUSE_KV_LO8_BITS=4,4,4,4
run agent4200 $P/prompts/agent4200.ids.txt kb_8484 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO8=0-27 HOUSHO_MUSE_KV_LO8_BITS=8,4,8,4
run agent4200 $P/prompts/agent4200.ids.txt kb_8080 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO8=0-27 HOUSHO_MUSE_KV_LO8_BITS=8,0,8,0
run agent4200 $P/prompts/agent4200.ids.txt kb_4040 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO8=0-27 HOUSHO_MUSE_KV_LO8_BITS=4,0,4,0
run agent4200 $P/prompts/agent4200.ids.txt kb_8088 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO8=0-27 HOUSHO_MUSE_KV_LO8_BITS=8,0,8,8
run agent4200 $P/prompts/agent4200.ids.txt kb_4088 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO8=0-27 HOUSHO_MUSE_KV_LO8_BITS=4,0,8,8
run agent4200 $P/prompts/agent4200.ids.txt kb_4044 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO8=0-27 HOUSHO_MUSE_KV_LO8_BITS=4,0,4,4
run code1500 $P/prompts/code1500.ids.txt kb_8888 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO8=0-27 HOUSHO_MUSE_KV_LO8_BITS=8,8,8,8
run code1500 $P/prompts/code1500.ids.txt kb_6666 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO8=0-27 HOUSHO_MUSE_KV_LO8_BITS=6,6,6,6
run code1500 $P/prompts/code1500.ids.txt kb_4444 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO8=0-27 HOUSHO_MUSE_KV_LO8_BITS=4,4,4,4
run code1500 $P/prompts/code1500.ids.txt kb_8484 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO8=0-27 HOUSHO_MUSE_KV_LO8_BITS=8,4,8,4
run code1500 $P/prompts/code1500.ids.txt kb_8080 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO8=0-27 HOUSHO_MUSE_KV_LO8_BITS=8,0,8,0
run code1500 $P/prompts/code1500.ids.txt kb_4040 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO8=0-27 HOUSHO_MUSE_KV_LO8_BITS=4,0,4,0
run code1500 $P/prompts/code1500.ids.txt kb_8088 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO8=0-27 HOUSHO_MUSE_KV_LO8_BITS=8,0,8,8
run code1500 $P/prompts/code1500.ids.txt kb_4088 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO8=0-27 HOUSHO_MUSE_KV_LO8_BITS=4,0,8,8
run code1500 $P/prompts/code1500.ids.txt kb_4044 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO8=0-27 HOUSHO_MUSE_KV_LO8_BITS=4,0,4,4
run ja3100 $P/prompts/ja3100.ids.txt kb_8888 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO8=0-27 HOUSHO_MUSE_KV_LO8_BITS=8,8,8,8
run ja3100 $P/prompts/ja3100.ids.txt kb_6666 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO8=0-27 HOUSHO_MUSE_KV_LO8_BITS=6,6,6,6
run ja3100 $P/prompts/ja3100.ids.txt kb_4444 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO8=0-27 HOUSHO_MUSE_KV_LO8_BITS=4,4,4,4
run ja3100 $P/prompts/ja3100.ids.txt kb_8484 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO8=0-27 HOUSHO_MUSE_KV_LO8_BITS=8,4,8,4
run ja3100 $P/prompts/ja3100.ids.txt kb_8080 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO8=0-27 HOUSHO_MUSE_KV_LO8_BITS=8,0,8,0
run ja3100 $P/prompts/ja3100.ids.txt kb_4040 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO8=0-27 HOUSHO_MUSE_KV_LO8_BITS=4,0,4,0
run ja3100 $P/prompts/ja3100.ids.txt kb_8088 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO8=0-27 HOUSHO_MUSE_KV_LO8_BITS=8,0,8,8
run ja3100 $P/prompts/ja3100.ids.txt kb_4088 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO8=0-27 HOUSHO_MUSE_KV_LO8_BITS=4,0,8,8
run ja3100 $P/prompts/ja3100.ids.txt kb_4044 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO8=0-27 HOUSHO_MUSE_KV_LO8_BITS=4,0,4,4
run doc8700 $P/prompts/doc8700.ids.txt kb_8888 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO8=0-27 HOUSHO_MUSE_KV_LO8_BITS=8,8,8,8
run doc8700 $P/prompts/doc8700.ids.txt kb_6666 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO8=0-27 HOUSHO_MUSE_KV_LO8_BITS=6,6,6,6
run doc8700 $P/prompts/doc8700.ids.txt kb_4444 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO8=0-27 HOUSHO_MUSE_KV_LO8_BITS=4,4,4,4
run doc8700 $P/prompts/doc8700.ids.txt kb_8484 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO8=0-27 HOUSHO_MUSE_KV_LO8_BITS=8,4,8,4
run doc8700 $P/prompts/doc8700.ids.txt kb_8080 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO8=0-27 HOUSHO_MUSE_KV_LO8_BITS=8,0,8,0
run doc8700 $P/prompts/doc8700.ids.txt kb_4040 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO8=0-27 HOUSHO_MUSE_KV_LO8_BITS=4,0,4,0
run doc8700 $P/prompts/doc8700.ids.txt kb_8088 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO8=0-27 HOUSHO_MUSE_KV_LO8_BITS=8,0,8,8
run doc8700 $P/prompts/doc8700.ids.txt kb_4088 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO8=0-27 HOUSHO_MUSE_KV_LO8_BITS=4,0,8,8
run doc8700 $P/prompts/doc8700.ids.txt kb_4044 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO8=0-27 HOUSHO_MUSE_KV_LO8_BITS=4,0,4,4
run long2675 $X/ref/long2675.hf_ids.txt kb_8888 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO8=0-27 HOUSHO_MUSE_KV_LO8_BITS=8,8,8,8
run long2675 $X/ref/long2675.hf_ids.txt kb_6666 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO8=0-27 HOUSHO_MUSE_KV_LO8_BITS=6,6,6,6
run long2675 $X/ref/long2675.hf_ids.txt kb_4444 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO8=0-27 HOUSHO_MUSE_KV_LO8_BITS=4,4,4,4
run long2675 $X/ref/long2675.hf_ids.txt kb_8484 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO8=0-27 HOUSHO_MUSE_KV_LO8_BITS=8,4,8,4
run long2675 $X/ref/long2675.hf_ids.txt kb_8080 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO8=0-27 HOUSHO_MUSE_KV_LO8_BITS=8,0,8,0
run long2675 $X/ref/long2675.hf_ids.txt kb_4040 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO8=0-27 HOUSHO_MUSE_KV_LO8_BITS=4,0,4,0
run long2675 $X/ref/long2675.hf_ids.txt kb_8088 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO8=0-27 HOUSHO_MUSE_KV_LO8_BITS=8,0,8,8
run long2675 $X/ref/long2675.hf_ids.txt kb_4088 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO8=0-27 HOUSHO_MUSE_KV_LO8_BITS=4,0,8,8
run long2675 $X/ref/long2675.hf_ids.txt kb_4044 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO8=0-27 HOUSHO_MUSE_KV_LO8_BITS=4,0,4,4
run gen615 $P/prompts/gen615.ids.txt kb_8888 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO8=0-27 HOUSHO_MUSE_KV_LO8_BITS=8,8,8,8
run gen615 $P/prompts/gen615.ids.txt kb_6666 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO8=0-27 HOUSHO_MUSE_KV_LO8_BITS=6,6,6,6
run gen615 $P/prompts/gen615.ids.txt kb_4444 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO8=0-27 HOUSHO_MUSE_KV_LO8_BITS=4,4,4,4
run gen615 $P/prompts/gen615.ids.txt kb_8484 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO8=0-27 HOUSHO_MUSE_KV_LO8_BITS=8,4,8,4
run gen615 $P/prompts/gen615.ids.txt kb_8080 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO8=0-27 HOUSHO_MUSE_KV_LO8_BITS=8,0,8,0
run gen615 $P/prompts/gen615.ids.txt kb_4040 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO8=0-27 HOUSHO_MUSE_KV_LO8_BITS=4,0,4,0
run gen615 $P/prompts/gen615.ids.txt kb_8088 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO8=0-27 HOUSHO_MUSE_KV_LO8_BITS=8,0,8,8
run gen615 $P/prompts/gen615.ids.txt kb_4088 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO8=0-27 HOUSHO_MUSE_KV_LO8_BITS=4,0,8,8
run gen615 $P/prompts/gen615.ids.txt kb_4044 HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_KV_LO8=0-27 HOUSHO_MUSE_KV_LO8_BITS=4,0,4,4
[ -n "${DRY:-}" ] || echo "end $(date -Is) gpu $($Q)"
