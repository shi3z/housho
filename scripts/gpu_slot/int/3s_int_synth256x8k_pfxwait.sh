#!/bin/bash
# muse-int, SYNTHETIC LOAD (invented shape, not recorded agents; greedy): 256 logical agents x 8K contexts on the real
# engine through the scheduler, everything on the GPU (no host tier), KV ring on, 58 GiB pool (capacity arithmetic:
# 256 x (8,192 x 13,312 B + 33 pages x 2.56 MB) = 49.5 GiB). Trace tests/data/traces/synth_256x8k.trace.json: all agents
# start at once, first prompt 6,214 tokens (2,152 shared prefix), then 8 turns of 200 generated + 50 tool tokens, tool
# wait 0.5 s, final context 8,128. Decoding rows per step capped at 128 (HOUSHO_DECODE_ROWS_MAX; 0 = no cap).
# HOUSHO_PREFIX_WAIT=1: the agents wait for the snapshot of the shared 2,152-token prefix instead of each evaluating it
# (compare with 3j, same trace, same cap, switch off). Identity first: 16 agents x 2 turns with the switch off and on
# must give the same hash. Pre-check first: 32 agents, 2 turns, with the page-table check. Up to 50 minutes (exempt from the 20-minute limit).
S=/tmp/claude-1000/s/361883821474/scratchpad; O=$S/int/scale; W=/home/shi3z/git/housho-muse-int
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader"
TR=$S/int/bin/trace_replay.v6; N=3s_int_synth256x8k_pfxwait
echo "start $(date -Is) gpu $($Q)"; sha256sum $TR; free -g | sed -n 2p
for i in $(seq 1 60); do [ "$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader)" -le 68 ] && break; sleep 10; done
for w in 0 1; do HOUSHO_NATIVE_BATCH=1024 HOUSHO_NATIVE_KV_GIB=58 HOUSHO_MUSE_KV_RING=1 HOUSHO_PREFIX_WAIT=$w HOUSHO_MUSE_KV_CHECK=1 timeout 300 $TR $M $W/tests/data/traces/synth_256x8k.trace.json --max-sessions 16 --max-turns 2 --seqs 262 --ctx-per-seq 8192 --out $O/$N.id$w.json > $O/$N.id$w.txt 2> $O/$N.id$w.err; echo "identity run, prefix wait $w: exit $?"; grep -E "^RESULT" $O/$N.id$w.txt | grep -oE "turns [0-9/]+|errors [0-9]+|prompt_tok_s [0-9.]+|wall_s [0-9.]+|hash [0-9a-f]+" | tr "\n" " "; echo; grep -oE "\"prefill_tokens\":[0-9]+|\"prefix_wait[a-z_]*\":[0-9]+|\"snapshot_(hits|misses)\":[0-9]+" $O/$N.id$w.txt | tr "\n" " "; echo; done
[ "$(grep -oE "hash [0-9a-f]+" $O/$N.id0.txt)" = "$(grep -oE "hash [0-9a-f]+" $O/$N.id1.txt)" ] && echo "PREFIX_WAIT_IDENTITY OK" || { echo "PREFIX_WAIT_IDENTITY FAILED: the large run is not started"; exit 4; }
export HOUSHO_PREFIX_WAIT=1
export HOUSHO_NATIVE_BATCH=1024 HOUSHO_NATIVE_KV_GIB=58 HOUSHO_MUSE_KV_RING=1 HOUSHO_MUSE_KV_VERBOSE=1 HOUSHO_DECODE_ROWS_MAX=128
HOUSHO_MUSE_KV_CHECK=1 HOUSHO_KV_POISON=1 timeout 400 $TR $M $W/tests/data/traces/synth_256x8k.trace.json --max-sessions 32 --max-turns 2 --seqs 262 --ctx-per-seq 8192 --out $O/$N.pre.json --label "$N pre-check" > $O/$N.pre.txt 2> $O/$N.pre.err
echo "pre-check exit $? $(date -Is) gpu $($Q)"; grep -E "^RESULT" $O/$N.pre.txt | cut -c1-500; grep -E "muse kv check|ERROR|error" $O/$N.pre.err $O/$N.pre.txt | cut -c1-1700 | head -5
grep -q "^RESULT.* errors 0 " $O/$N.pre.txt || { echo "pre-check failed: the large run is not started"; exit 3; }
for i in $(seq 1 60); do [ "$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader)" -le 68 ] && break; sleep 10; done
echo "after cooling: $(date -Is) gpu $($Q)"
export HOUSHO_STEP_LOG=$O/$N.steps.txt
timeout 2800 $TR $M $W/tests/data/traces/synth_256x8k.trace.json --seqs 262 --ctx-per-seq 8192 --time-limit 2500 --out $O/$N.json --label "$N" > $O/$N.txt 2> $O/$N.err
echo "trace_replay exit $? $(date -Is) gpu $($Q)"; free -g | sed -n 2p
grep -E "KV ring|trace_replay:|  +[0-9]+ s:" $O/$N.err | cut -c1-300
grep -E "^RESULT" $O/$N.txt | cut -c1-900; grep -c ERROR $O/$N.txt
python3 -I $W/scripts/replay_report.py $O/$N.json
python3 -I $W/scripts/fit_step_model.py $O/$N.steps.txt --json $O/$N.fit.json
python3 -I -c "
import json,sys
j=json.load(open(sys.argv[1])); m=j.get('engine_memory',{}); print('prefix', {k:j['stats'].get(k) for k in ('prefill_tokens','cached_tokens','snapshot_hits','snapshot_misses','prefix_waits','prefix_wait_hits')}); print('kv_pools', json.dumps(m.get('kv_pools')))
c=sorted(p['completion_s'] for p in j['per_session']); n=len(c)
print('agent completion s: p50 %.0f p95 %.0f max %.0f; agents that finished all turns: %d of %d' % (c[n//2], c[int(n*0.95)-1], c[-1], sum(p['turns']==p['turns_in_trace'] for p in j['per_session']), n))
g=[p['generated']/max(1e-9,p['completion_s']) for p in j['per_session']]; g.sort(); print('per-agent generated tok/s: p50 %.2f min %.2f max %.2f' % (g[n//2], g[0], g[-1]))
" $O/$N.json
echo "end $(date -Is) gpu $($Q)"
