#!/bin/bash
# muse-int: precision pilot, identity guard on the SECOND binary (muse-prec bb40f83; amendment 4): as 3zzb9e3000, plus arm C.
# the DEFAULT arm of the muse-prec binary gives the same greedy replies as the muse-int server (bin_serve15) on three
# chat prompts (about 40, 2,300 and 8,500 tokens; temperature 0, 200 tokens). The high-precision arm's replies are
# printed for information (they may differ). Three server starts, each stopped by its pid. At most 15 minutes.
S=/tmp/claude-1000/s/361883821474/scratchpad; W=/home/shi3z/git/housho-muse-int
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader"
D=$S/int/prec_ident2; rm -rf $D; mkdir -p $D
echo "start $(date -Is) gpu $($Q)"
if pgrep -x housho-serve > /dev/null; then echo "a housho-serve is running: not started"; exit 4; fi
if ss -ltn | grep -q ":8191 "; then echo "port 8191 is taken: not started"; exit 5; fi
python3 -I - $W/benchmarks/coop/data/material.txt $D <<'PY'
import json, sys
t = open(sys.argv[1]).read()
for i, n in enumerate((0, 8000, 30000)):
    body = (t[:n] + "\n\n" if n else "") + "List three function declarations you would look at first to understand how a prompt is tokenized, one per line, and say in one sentence why."
    json.dump({"messages": [{"role": "user", "content": body}], "max_tokens": 200, "temperature": 0}, open("%s/req%d.json" % (sys.argv[2], i), "w"))
PY
run() { # label, bin dir, env...
  local label=$1 bin=$2; shift 2
  sha256sum $bin/housho-serve
  env HOUSHO_NATIVE_BATCH=1024 HOUSHO_NATIVE_KV_GIB=24 "$@" $bin/housho-serve --model $M --seqs 4 --ctx-per-seq 16384 --port 8191 --data $D/serve_$label > $D/serve_$label.log 2>&1 &
  local pid=$!
  for i in $(seq 120); do curl -sf -m 2 http://127.0.0.1:8191/v1/stats > /dev/null && break; kill -0 $pid 2>/dev/null || { echo "$label: server did not start"; tail -3 $D/serve_$label.log; return 1; }; sleep 2; done
  for i in 0 1 2; do
    curl -s -m 300 -H 'Content-Type: application/json' --data-binary @$D/req$i.json http://127.0.0.1:8191/v1/chat/completions > $D/${label}_$i.json
    python3 -I -c "
import json,sys,hashlib
j=json.load(open(sys.argv[1])); m=j.get('choices',[{}])[0].get('message',{}); s=(m.get('reasoning_content') or m.get('reasoning') or '')+'|'+(m.get('content') or '')
print(sys.argv[2], 'prompt', sys.argv[3], 'usage', json.dumps(j.get('usage')), 'reply sha', hashlib.sha256(s.encode()).hexdigest()[:16], 'chars', len(s), 'error' if 'error' in j else '')
open(sys.argv[1]+'.txt','w').write(s)" $D/${label}_$i.json $label $i
  done
  echo "$label: gpu $($Q)"
  kill $pid; wait $pid 2>/dev/null
  sleep 3
}
run int $S/int/bin_serve15
run prec_default $S/int/bin_prec2
run prec_high $S/int/bin_prec2 HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_KV_LO=all
run prec_j3 $S/int/bin_prec2 HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_KV_LO8=0-27
for i in 0 1 2; do cmp -s $D/int_$i.json.txt $D/prec_default_$i.json.txt && echo "IDENTITY prompt $i: muse-prec default EQUAL to muse-int" || echo "IDENTITY prompt $i: muse-prec default DIFFERS from muse-int"; cmp -s $D/prec_default_$i.json.txt $D/prec_high_$i.json.txt && echo "  high-precision arm: equal reply" || echo "  high-precision arm: other reply (information)"; cmp -s $D/prec_default_$i.json.txt $D/prec_j3_$i.json.txt && echo "  j3_28 arm: equal reply" || echo "  j3_28 arm: other reply (information)"; done
pgrep -x housho-serve > /dev/null && echo "WARNING: a housho-serve is still running"
echo "end $(date -Is) gpu $($Q)"
