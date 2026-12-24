#!/bin/bash
# REAL AGENTS, output by reference off (A) against on (B): docs/tool-dedup-study.md section 7. Development comparison on
# the 8 pilot tasks, not an official score. For the integration agent; nothing here was run by the author.
#   outref_run.sh <job name> '<extra session options, "" for A>'
# Needs a housho-serve built from a tree that contains the output_ref switch, in $DEDUP_BIN (default
# $S/dedup/bin_serve). Official task definitions, limits and verifiers unchanged; no verifier output is read.
# Protocol of the stall pairs (8 concurrent, mode D, 20,000 generated tokens), ring default, budget from the sweep. Hard timeout 3240 s.
JOB=$1; XOPT=${2:-}
S=/tmp/claude-1000/s/361883821474/scratchpad; W=${DEDUP_TREE:-/home/shi3z/git/housho-muse-int}; BIN=${DEDUP_BIN:-$S/dedup/bin_serve}
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader"
OUT=results/muse-int/outref
BUD=${OUTREF_BUDGET:-48000}                       # the budget chosen by the sweep (docs/muse-context-budget-protocol.md); 48,000 unless set
echo "context budget $BUD"
cd $W || exit 1
[ -n "$JOB" ] || { echo "usage: outref_run.sh <job> [options]"; exit 2; }
[ -e $OUT/$JOB/summary.json ] && { echo "$JOB exists: not run again"; exit 0; }
grep -q out_grep $BIN/housho-serve || { echo "$BIN/housho-serve has no output_ref switch: not started"; exit 6; }
if pgrep -x housho-serve > /dev/null; then echo "a housho-serve is running: not started"; exit 4; fi
if ss -ltn | grep -q ":8191 "; then echo "port 8191 is taken by another program: not started"; exit 5; fi
echo "start $(date -Is) gpu $($Q); docker networks $(docker network ls -q | wc -l), containers $(docker ps -q | wc -l)"
for i in $(seq 1 60); do [ "$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader)" -le 70 ] && break; sleep 10; done
sha256sum $BIN/housho-serve
unset HOUSHO_TOOL_OUTPUT_REF                      # the condition is set by the session option only
unset HOUSHO_MUSE_KV_RING                         # ring default (on), both arms: as the budget sweep and the append-only runs
export HOUSHO_NATIVE_BATCH=1024 HOUSHO_NATIVE_KV_GIB=48
BIN=$BIN PORT=8191 OUT_LADDER=$OUT JOB=$JOB SEQS=48 CTX=65536 SNAPSHOTS=4 EXPERIENCE=$OUT/$JOB/experience HARBOR_MODEL=housho/muse-glimmer-1.5-30b-int4-q4_k \
  OPTIONS='{"token_budget":20000,"context_budget":'"$BUD"',"context_budget_max":'"$BUD"',"compact_target":0.25,"stable_prefix":true'"$XOPT"'}' SERVE_ARGS="--prefill-chunk 1024" timeout -s INT 3240 scripts/run_terminal_bench.sh $M pilot D 8 1
RC=$?; grep -q muse-glimmer $OUT/$JOB/stats_before.json || echo "WRONG SERVER: stats_before.json is not from a Muse housho-serve"
echo "run script exit $RC $(date -Is) gpu $($Q)"
if pgrep -x housho-serve > /dev/null; then echo "server still up: stopping it"; pkill -x housho-serve; sleep 5; fi
echo "docker after: networks $(docker network ls -q | wc -l), containers $(docker ps -q | wc -l)"
cat $OUT/$JOB/command.txt
python3 scripts/summarize_harbor_job.py $OUT/$JOB > $OUT/$JOB/summary.txt 2>&1; head -c 2600 $OUT/$JOB/summary.txt
python3 scripts/time_budget.py $OUT/$JOB --out $OUT/_analysis 2>&1 | head -n 45 | cut -c1-400
# the switch's own counters, from the server-side session records (no trial directory, no verifier file is opened)
python3 - $OUT/$JOB <<'PY'
import glob, json, sys
tot = dict(out_refs=0, out_ref_hidden_chars=0, out_ref_reads=0, tool_calls=0, generated_tokens=0, pf_tool=0, turns=0)
for p in glob.glob(sys.argv[1] + "/serve/s*/session.json"):
    r = json.load(open(p)).get("result", {})
    for k in tot:
        tot[k] += int(r.get(k, 0) or 0)
print("OUTREF_COUNTERS", json.dumps(tot))
PY
grep -ciE "error|exception|nan" $OUT/$JOB/serve.log; tail -n 4 $OUT/$JOB/serve.log | cut -c1-300
echo "end $(date -Is) gpu $($Q)"
