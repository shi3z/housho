#!/bin/bash
# muse-int, SYNTHETIC LOAD (invented shape; greedy): agent tiers on the GPU, A/B. 128 logical agents x 8K, shared prefix
# 5,120, 4 turns; every 4th agent has 0.5 s tool waits, the others 20-60 s (most agents idle most of the time). GPU
# pool 10 GiB + 16 GiB host tier, ring on: 128 agents need about 16 GB of private K/V (arithmetic), so about 40 %
# must live on the host. A: engine's least-recently-used eviction only. B: HOUSHO_AGENT_TIERS=1, dormant after 15 s.
# Compared: replies (hash; must be equal), evictions / restores, compute stalls, TTFT, tok/s. Hot after the first
# minutes: sustained-load numbers. Each run stops at 660 s. About 26 minutes.
S=/tmp/claude-1000/s/361883821474/scratchpad; O=$S/int/tiers; W=/home/shi3z/git/housho-muse-int; mkdir -p $O
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader"
TR=$S/int/bin/trace_replay.v11; T=$W/tests/data/traces/synth_128x8k_p5120_mixwait.trace.json
echo "start $(date -Is) gpu $($Q)"; sha256sum $TR; free -g | sed -n 2p
export HOUSHO_PREFIX_WAIT=1 HOUSHO_NATIVE_BATCH=1024 HOUSHO_NATIVE_KV_GIB=10 HOUSHO_KV_HOST_GIB=16 HOUSHO_DECODE_BATCH=128 HOUSHO_TIER_DORMANT_S=15
for run in A:0 B:1; do
  name=tiers128_${run%%:*}; t=${run##*:}
  for i in $(seq 1 60); do [ "$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader)" -le 68 ] && break; sleep 10; done
  echo "=== $name HOUSHO_AGENT_TIERS=$t: $(date -Is) gpu $($Q)"
  HOUSHO_AGENT_TIERS=$t HOUSHO_STEP_LOG=$O/$name.steps.txt timeout 780 $TR $M $T --seqs 136 --ctx-per-seq 8192 --time-limit 660 --out $O/$name.json --label $name > $O/$name.txt 2> $O/$name.err
  echo "exit $? $(date -Is) gpu $($Q)"; free -g | sed -n 2p
  grep -E "^RESULT" $O/$name.txt | cut -c1-700; echo "errors: $(grep -c ERROR $O/$name.txt)"
  python3 -I -c "
import json,sys
j=json.load(open(sys.argv[1])); st=j['stats']; m=j.get('engine_memory',{})
print('tiers', {k:v for k,v in st.items() if k.startswith('tier_') or k.startswith('mem_')})
print('engine', {k:m.get(k) for k in ('evictions','auto_evictions','restores','pages_to_host','pages_to_gpu','bytes_to_host','bytes_to_gpu','host_pages_in_use')})
for p in ('global','local'):
    q=m.get('kv_pools',{}).get(p,{}); print(p, {k:q.get(k) for k in ('evictions','auto_evictions','restores','stall_s','host_wait_s','xfer_s','gpu_bytes_in_use','host_pages_in_use')})
c=sorted(p['completion_s'] for p in j['per_session']); n=len(c)
print('agents that finished all turns: %d of %d; completion p50 %.0f max %.0f s' % (sum(p['turns']==p['turns_in_trace'] for p in j['per_session']), n, c[n//2], c[-1]))
" $O/$name.json
done
echo "hashes: $(grep -ho 'hash [0-9a-f]*' $O/tiers128_A.txt | head -1) / $(grep -ho 'hash [0-9a-f]*' $O/tiers128_B.txt | head -1) (equal only if both runs completed the same turns)"
echo "end $(date -Is) gpu $($Q)"
