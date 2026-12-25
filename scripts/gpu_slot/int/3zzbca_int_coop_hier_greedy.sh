#!/bin/bash
# muse-int, COOPERATIVE workload (not Terminal-Bench): three-level cell (PROTOCOL.md addendum 3), greedy.
# Four arms, each its own process started at <= 68 C. Stated: up to 40 minutes (uncached arm ~ 460K prompt rows).
S=/tmp/claude-1000/s/361883821474/scratchpad; W=/home/shi3z/git/housho-muse-int
BIN=$S/int/bin/coop_bench.v19
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used,power.draw --format=csv,noheader"
OUT=$W/results/coop/raw/hier_greedy; mkdir -p $OUT
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN
export HOUSHO_NATIVE_BATCH=1024 HOUSHO_DECODE_BATCH=128 HOUSHO_NATIVE_KV_GIB=48 HOUSHO_DUP_CENSUS=1
for arm in hier flat3 auto3 uncached3; do
  for i in $(seq 60); do t=$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader); [ "$t" -le 68 ] && break; sleep 10; done; echo "cooled: $($Q)"
  HOUSHO_PREFIX_WAIT=$([ $arm = auto3 ] && echo 1 || echo 0) timeout 1000 $BIN $M --material $W/benchmarks/coop/data/material.txt --assignments $W/benchmarks/coop/data/assignments.json --out-dir $OUT \
    --cells $arm:2048:32:0 --greedy 2>&1 | grep -E "COOP|rror|what\(\)|not inside|does not fit|too short|three-level" | cut -c1-1400
  echo "exit ${PIPESTATUS[0]} $(date -Is) gpu $($Q)"
done
python3 -I - $OUT <<'PY'
import json, sys, glob
r = {}
for f in sorted(glob.glob(sys.argv[1] + "/coop_*.json")):
    j = json.load(open(f)); r[j["arm"]] = j
ref = r.get("uncached3")
for a, j in r.items():
    same = ref and [w["reply_hash"] for w in j["workers"]] == [w["reply_hash"] for w in ref["workers"]]
    diff = [w["id"] for w, v in zip(j["workers"], ref["workers"]) if w["reply_hash"] != v["reply_hash"]] if ref else []
    print("HIER %s: replies %s the uncached arm%s" % (a, "EQUAL to" if same else "DIFFER from", "" if same else " (workers %s)" % diff))
PY
echo "end $(date -Is) gpu $($Q)"
