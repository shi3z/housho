#!/bin/bash
# Stall rebuild (A) against stall notice appended (B) at a 48,000-token context budget.
# Protocol: docs/stall-append-protocol.md (registered before any run). Same binary for both, the option only.
#   scripts/stall_append.sh <model.gguf> <dir with housho-serve of branch vcm3-speed>
set -u
cd "$(dirname "$0")/.."
M=$1; BINDIR=$(cd "$2" && pwd); O=results/official_benchmarks/dev_stall_append
BASE='"token_budget":20000,"context_budget":48000,"context_budget_max":48000,"compact_target":0.25,"stable_prefix":true'
for RUN in 1 2; do
    [ $RUN = 1 ] && ORDER="A B" || ORDER="B A"
    for C in $ORDER; do
        [ $C = A ] && X="{$BASE}" || X="{$BASE,\"stall_append\":true}"
        while [ "$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader)" -gt 70 ]; do sleep 30; done
        BIN=$BINDIR TAG=_tok20k_cb48_${C}_r$RUN BASE_OPTIONS="$X" SWEEP_OUT=$O scripts/think_sweep.sh "$M" T512 pilot
    done
done
echo STALL_APPEND_DONE
