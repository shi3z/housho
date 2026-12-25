#!/bin/bash
# muse-int, SYNTHETIC LOAD (invented shape, not recorded agents; greedy): 512 logical agents x 8K contexts through the
# scheduler with the ring ON and the HOST TIER: 40 GiB GPU pool + 28 GiB of pinned host memory. Capacity arithmetic:
# shared prefix 5,120 tokens (80 global pages once), per agent 48 private global pages (40.9 MB) + 33 local pages
# (84.3 MB) = 125 MB -> 512 agents = 64.1 GB = 59.7 GiB: more than the 40 GiB GPU pool, so about a third of the agents
# live on the host at any time; host RAM stays > 16 GB free (checked with free before / after).
# Trace synth_512x8k_p5120: all agents start at once, first prompt 7,178 tokens of which 5,120 are the shared prefix
# (HOUSHO_PREFIX_WAIT=1: evaluated once), then 4 turns of 200 generated + 50 tool tokens; at most 128 decoding rows
# per step. Requires 3p1 (ring + host tier identity) and the prefix-wait identity of 3s to have passed. <= 58 minutes with the cool-downs.
S=/tmp/claude-1000/s/361883821474/scratchpad; O=$S/int/scale; W=/home/shi3z/git/housho-muse-int
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader"
TR=$S/int/bin/trace_replay.v6; N=3z_int_synth512x8k_host
echo "start $(date -Is) gpu $($Q)"; sha256sum $TR; free -g | sed -n 2p
for i in $(seq 1 60); do [ "$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader)" -le 68 ] && break; sleep 10; done
export HOUSHO_PREFIX_WAIT=1
export HOUSHO_NATIVE_BATCH=1024 HOUSHO_NATIVE_KV_GIB=40 HOUSHO_KV_HOST_GIB=28 HOUSHO_MUSE_KV_RING=1 HOUSHO_MUSE_KV_VERBOSE=1 HOUSHO_DECODE_ROWS_MAX=128
HOUSHO_MUSE_KV_CHECK=1 HOUSHO_KV_POISON=1 timeout 400 $TR $M $W/tests/data/traces/synth_512x8k_p5120.trace.json --max-sessions 32 --max-turns 2 --seqs 520 --ctx-per-seq 8192 --out $O/$N.pre.json --label "$N pre-check" > $O/$N.pre.txt 2> $O/$N.pre.err
echo "pre-check exit $? $(date -Is) gpu $($Q)"; grep -E "^RESULT" $O/$N.pre.txt | cut -c1-500; grep -E "muse kv check|ERROR|error" $O/$N.pre.err $O/$N.pre.txt | cut -c1-1700 | head -5
grep -q "^RESULT.* errors 0 " $O/$N.pre.txt || { echo "pre-check failed: the large run is not started"; exit 3; }
for i in $(seq 1 60); do [ "$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader)" -le 68 ] && break; sleep 10; done
echo "after cooling: $(date -Is) gpu $($Q)"
export HOUSHO_STEP_LOG=$O/$N.steps.txt
timeout 2500 $TR $M $W/tests/data/traces/synth_512x8k_p5120.trace.json --seqs 520 --ctx-per-seq 8192 --time-limit 2300 --out $O/$N.json --label "$N" > $O/$N.txt 2> $O/$N.err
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
