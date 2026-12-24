#!/bin/bash
# Context budget comparison registered in docs/context-budget-protocol.md. Conditions, order and options are fixed here.
#   scripts/ctx_budget.sh <model.gguf>
set -u
cd "$(dirname "$0")/.."
M=$1; O=results/official_benchmarks/dev_ctx_budget
for RUN in 1 2; do
    [ $RUN = 1 ] && ORDER="12 16 32 64" || ORDER="64 32 16 12"
    for C in $ORDER; do
        case $C in
            12) X='"context_budget":12000,"context_budget_max":24000'; CTX=65536 ;;   # the configuration of the T512 runs
            16) X='"context_budget":16000,"context_budget_max":24000'; CTX=65536 ;;
            32) X='"context_budget":32000,"context_budget_max":32000'; CTX=65536 ;;
            64) X='"context_budget":64000,"context_budget_max":64000'; CTX=81920 ;;
        esac
        while [ "$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader)" -gt 70 ]; do sleep 30; done
        BIN=build-ledger TAG=_tok20k_cb${C}_r$RUN BASE_OPTIONS="{\"token_budget\":20000,$X}" SWEEP_OUT=$O SWEEP_CTX=$CTX scripts/think_sweep.sh "$M" T512 pilot
    done
done
echo CTX_BUDGET_DONE
