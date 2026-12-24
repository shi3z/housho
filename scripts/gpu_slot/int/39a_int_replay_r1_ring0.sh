#!/bin/bash
# muse-int, SYNTHETIC LOAD: trace replay (tests/trace_replay.cpp) of load_default_p32 (27 sessions of the OLD model's
# real agents: turn shapes, tool waits and compactions as logged; Muse's own turn shapes differ) on the Muse engine,
# replicate 1, KV ring 0. 27 sessions; worst case 27 x 24.5k positions x 53,248 B = 33 GiB of K/V: fits the 56 GiB pool without the ring.
# Greedy, exact logged generation lengths, tool waits as logged; no turn starts after 840 s (the slot limit), so this is
# the first 14 minutes of the load, not the whole trace.
S=/tmp/claude-1000/s/361883821474/scratchpad; O=$S/int/replay; W=/home/shi3z/git/housho-muse-int
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader"
TR=$S/int/bin/trace_replay.v2
echo "start $(date -Is) gpu $($Q)"; sha256sum $TR
for i in $(seq 1 60); do [ "$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader)" -le 68 ] && break; sleep 10; done
echo "after cooling: $(date -Is) gpu $($Q)"
export HOUSHO_NATIVE_BATCH=1024 HOUSHO_NATIVE_KV_GIB=56 HOUSHO_MUSE_KV_RING=0 HOUSHO_MUSE_KV_VERBOSE=1 HOUSHO_STEP_LOG=$O/39a_int_replay_r1_ring0.steps.txt
timeout 1080 $TR $M $W/tests/data/traces/load_default_p32.trace.json --replicate 1 --ctx-per-seq 32768 --time-limit 840 --out $O/39a_int_replay_r1_ring0.json --label "39a_int_replay_r1_ring0" > $O/39a_int_replay_r1_ring0.txt 2> $O/39a_int_replay_r1_ring0.err
echo "trace_replay exit $? $(date -Is) gpu $($Q)"
grep -E "KV ring|trace_replay:|  +[0-9]+ s:" $O/39a_int_replay_r1_ring0.err | cut -c1-300
grep -E "^RESULT" $O/39a_int_replay_r1_ring0.txt | cut -c1-900
grep -c ERROR $O/39a_int_replay_r1_ring0.txt
python3 -I $W/scripts/replay_report.py $O/39a_int_replay_r1_ring0.json
python3 -I $W/scripts/fit_step_model.py $O/39a_int_replay_r1_ring0.steps.txt --json $O/39a_int_replay_r1_ring0.fit.json
echo "end $(date -Is) gpu $($Q)"
