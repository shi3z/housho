#!/bin/bash
# muse-int: ring K/V + HOST TIER under the scheduler (SYNTHETIC load, greedy): 40 agents x 4K contexts (5.6 GB of K/V
# with the ring) through trace replay, (a) reference: 20 GiB GPU pool, no host tier; (b) 3 GiB GPU pool + 6 GiB of
# pinned host memory: sequences are evicted to the host and restored; (c) as (b) with rotation every 64 tokens.
# All with the page-table check and poisoned freed pages. The hashes of (a), (b), (c) must be equal. About 15 minutes.
S=/tmp/claude-1000/s/361883821474/scratchpad; O=$S/int/host; W=/home/shi3z/git/housho-muse-int; mkdir -p $O
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader"
TR=$S/int/bin/trace_replay.v6; T=$W/tests/data/traces/synth_40x4k.trace.json
echo "start $(date -Is) gpu $($Q)"; sha256sum $TR; free -g | sed -n 2p
export HOUSHO_NATIVE_BATCH=1024 HOUSHO_MUSE_KV_RING=1 HOUSHO_MUSE_KV_VERBOSE=1 HOUSHO_MUSE_KV_CHECK=1 HOUSHO_KV_POISON=1
run() { n=$1; shift; echo "=== $n: $*"; env "$@" timeout 420 $TR $M $T --seqs 46 --ctx-per-seq 4096 $EXTRA --out $O/$n.json --label $n > $O/$n.txt 2> $O/$n.err; echo "exit $? $(date -Is) gpu $($Q)"
  grep -E "^RESULT" $O/$n.txt | grep -oE "turns [0-9/]+|errors [0-9]+|wall_s [0-9.]+|generated_tok_s [0-9.]+|prompt_tok_s [0-9.]+|hash [0-9a-f]+" | tr "\n" " "; echo
  grep -E "KV ring|what\(\)|error|muse kv check" $O/$n.err | cut -c1-260 | head -4
  python3 -I -c "
import json,sys
j=json.load(open(sys.argv[1])); m=j.get('engine_memory',{}); p=m.get('kv_pools',{})
print('tier', {k:m.get(k) for k in ('kv_tiered','evictions','auto_evictions','restores','pages_to_host','pages_to_gpu','bytes_to_host','bytes_to_gpu')})
for k in ('global','local'):
    q=p.get(k,{}); print(k, {x:q.get(x) for x in ('evictions','restores','auto_evictions','bytes_to_host','bytes_to_gpu','xfer_s','stall_s','host_wait_s','check_read_pages_max_per_row_layer')})
s=j.get('stats',{}); print('sched', {k:s.get(k) for k in ('mem_waits','rotated_out','rotated_in','idle_blocked_s')})
" $O/$n.json 2>&1 | cut -c1-600; }
EXTRA=""; run a_ref HOUSHO_NATIVE_KV_GIB=20
EXTRA=""; run b_host HOUSHO_NATIVE_KV_GIB=3 HOUSHO_KV_HOST_GIB=6
EXTRA="--rotate-quantum-tokens 64"; run c_host_rotate HOUSHO_NATIVE_KV_GIB=3 HOUSHO_KV_HOST_GIB=6
h() { grep -oE "hash [0-9a-f]+" $O/$1.txt; }
[ -n "$(h a_ref)" ] && [ "$(h a_ref)" = "$(h b_host)" ] && [ "$(h a_ref)" = "$(h c_host_rotate)" ] && echo "RING_HOST_SCHED OK" || echo "RING_HOST_SCHED FAILED"
free -g | sed -n 2p; echo "end $(date -Is) gpu $($Q)"
