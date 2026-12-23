#!/bin/bash
# VCM3 in the engine: 32 recurrent states on the GPU, 64 / 128 / 256 logical agents.
#   scripts/vcm3_engine.sh <build dir> <model.gguf> <out dir>
# Step 1 (exactness), per N: a reference in waves of 32 without state seats (no state ever leaves the GPU), then all N
# at once with HOUSHO_STATE_SEATS=32; tokens and the 8 largest logits of every generated position must be identical,
# and the prompt tokens evaluated must be the same number. 128 only after 64 is identical, 256 only after 128.
# Step 2 (only if 64 was identical), 64 agents with a tool wait, no logits captured: where the state transfers are
# started and whether they overlap computation:
#   lazy   a state leaves when a step needs its buffer
#   idle   a context whose turn ended sends its state out at once if others wait for a seat (state_evict_idle)
#   *_sync the same with every transfer waited for where it starts (HOUSHO_STATE_XFER_SYNC=1): nothing overlaps
B=$1; M=$2; O=$3; mkdir -p $O
gpu() { nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader | tr -d ' '; }
run() { local name=$1; shift; echo "== $name: $* (gpu before: $(gpu))" > $O/$name.txt; "$@" >> $O/$name.txt 2>&1; echo $? > $O/$name.exit
        echo "gpu after: $(gpu)" >> $O/$name.txt; echo "$name exit $(cat $O/$name.exit) $(grep -o '"tok_s":[0-9.]*' $O/$name.txt) $(gpu) $(date +%H:%M:%S)"; }
same=1
for n in 64 128 256; do
    run ref_a$n $B/vcm3_engine_check $M --agents $n --wave 32 --out $O/ref_a$n.agents
    run seats_a$n env HOUSHO_STATE_SEATS=32 $B/vcm3_engine_check $M --agents $n --out $O/seats_a$n.agents
    lines=$(wc -l < $O/ref_a$n.agents); differ=$(diff $O/ref_a$n.agents $O/seats_a$n.agents | grep -c '^<')
    pe_ref=$(grep -o '"prompt_evaluated":[0-9]*' $O/ref_a$n.txt); pe=$(grep -o '"prompt_evaluated":[0-9]*' $O/seats_a$n.txt)
    echo "COMPARE agents $n: $lines agent-turns, $differ differ; prompt evaluated reference ${pe_ref#*:} seats ${pe#*:}; exits $(cat $O/ref_a$n.exit) $(cat $O/seats_a$n.exit)"
    if [ "$differ" != 0 ] || [ "$lines" = 0 ] || [ "$pe_ref" != "$pe" ] || [ "$(cat $O/ref_a$n.exit)$(cat $O/seats_a$n.exit)" != 00 ]; then same=0; echo "STOP: not identical at $n agents"; break; fi
done
if [ $same = 1 ] || [ "$n" != 64 ]; then
    A="--agents 64 --capture 0 --rounds 6 --tool-wait-ms 300"
    run async_lazy env HOUSHO_STATE_SEATS=32 $B/vcm3_engine_check $M $A --idle-evict 0 --out $O/async_lazy.agents
    run async_idle env HOUSHO_STATE_SEATS=32 $B/vcm3_engine_check $M $A --idle-evict 1 --out $O/async_idle.agents
    run sync_lazy env HOUSHO_STATE_SEATS=32 HOUSHO_STATE_XFER_SYNC=1 $B/vcm3_engine_check $M $A --idle-evict 0 --out $O/sync_lazy.agents
    run sync_idle env HOUSHO_STATE_SEATS=32 HOUSHO_STATE_XFER_SYNC=1 $B/vcm3_engine_check $M $A --idle-evict 1 --out $O/sync_idle.agents
    run async_lazy2 env HOUSHO_STATE_SEATS=32 $B/vcm3_engine_check $M $A --idle-evict 0 --out $O/async_lazy2.agents
    for v in async_idle sync_lazy sync_idle async_lazy2; do echo "COMPARE tokens $v vs async_lazy: $(diff $O/async_lazy.agents $O/$v.agents | grep -c '^<') of $(wc -l < $O/async_lazy.agents) differ"; done
fi
grep -h VCM3ENGINE_RESULT $O/*.txt > $O/results.jsonl
echo VCM3_ENGINE_DONE
