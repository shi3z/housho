#!/bin/bash
# muse-int with origin/main merged (Muse is the default model), REAL AGENTS (development measurement, not an official
# score): the BARE DEFAULTS. housho-serve is started WITHOUT --model and without --ctx-per-seq; the sessions name no
# context budget, compact_target or stable_prefix (the server's defaults: Muse 48,000). Only token_budget 20,000 is set,
# as in every earlier run, and --prefill-chunk 1024 / 48 places as before. HOUSHO_NATIVE_KV_GIB is NOT set (default 8),
# no prefix wait, ring default. 8 concurrent pilot tasks x 1. Question: does the bare default reproduce the 7-8 %
# re-prefill share of wall time of the A runs (which also set compact_target 0.25 and stable_prefix)? Is 8 GiB enough?
# Official task definitions, limits and verifiers unchanged. Hard timeout 3240 s (stated: longer than 20 minutes).
S=/tmp/claude-1000/s/361883821474/scratchpad; W=/home/shi3z/git/housho-muse-int
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader"
OUT=results/muse-int/defaults; JOB=muse_bare_default_p8; B=$S/int/bin_serve12
cd $W || exit 1
[ -e $OUT/$JOB/summary.json ] && { echo "$JOB exists: not run again"; exit 0; }
if pgrep -x housho-serve > /dev/null; then echo "a housho-serve is running: not started"; exit 4; fi
if ss -ltn | grep -q ":8191 "; then echo "port 8191 is taken by another program: not started"; exit 5; fi
echo "start $(date -Is) gpu $($Q)"
for i in $(seq 1 60); do [ "$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader)" -le 70 ] && break; sleep 10; done
echo "cooled: $($Q)"; sha256sum $B/housho-serve
mkdir -p $OUT/$JOB
unset HOUSHO_MODEL HOUSHO_NATIVE_KV_GIB HOUSHO_PREFIX_WAIT HOUSHO_MUSE_KV_RING
export HOUSHO_NATIVE_BATCH=1024 HOUSHO_MUSE_STEP_STATS=1 HOUSHO_STEP_LOG=$W/$OUT/${JOB}_steps.txt
$B/housho-serve --seqs 48 --port 8191 --data $OUT/$JOB/serve --experience $OUT/$JOB/experience --snapshots 4 --prefill-chunk 1024 > $OUT/$JOB/serve.log 2>&1 &
SRV=$!
for i in $(seq 1 120); do curl -sf -m 2 http://127.0.0.1:8191/v1/stats > /dev/null && break; kill -0 $SRV 2>/dev/null || break; sleep 2; done
if ! curl -sf -m 2 http://127.0.0.1:8191/v1/stats > $OUT/$JOB/stats_start.json; then echo "SERVER WITHOUT --model DID NOT START"; tail -n 8 $OUT/$JOB/serve.log | cut -c1-300; kill $SRV 2>/dev/null; exit 6; fi
python3 -I -c "
import json,sys; d=json.load(open(sys.argv[1])); print('server without --model: architecture', d.get('architecture'), '| chat', d.get('chat_format'), '| kv_total_positions', d.get('kv_total_positions'), '| default sampling', d.get('default_sampling'))" $OUT/$JOB/stats_start.json
head -n 12 $OUT/$JOB/serve.log | cut -c1-260
( while true; do echo "$(date +%s) load $(cut -d" " -f1-3 /proc/loadavg) idle $(vmstat 1 2 | tail -1 | awk '{print $15}') memfree_gb $(awk '/MemAvailable/ {printf "%.1f", $2/1048576}' /proc/meminfo) containers $(docker ps -q | wc -l)"; sleep 28; done ) > $OUT/${JOB}_hostload.txt 2>/dev/null &
HL=$!
( while true; do sleep 30; curl -sf -m 5 http://127.0.0.1:8191/v1/stats 2>/dev/null | tr -d '\n'; echo; done ) > $OUT/${JOB}_stats.jsonl 2>/dev/null &
SL=$!
BIN=$B PORT=8191 OUT_LADDER=$OUT JOB=$JOB OPTIONS='{"token_budget":20000}' timeout -s INT 3240 scripts/run_terminal_bench.sh default pilot D 8 1
RC=$?
curl -sf -m 5 http://127.0.0.1:8191/v1/stats > $OUT/$JOB/stats_after_own.json
kill $HL $SL 2>/dev/null
kill $SRV 2>/dev/null; for i in $(seq 1 20); do kill -0 $SRV 2>/dev/null || break; sleep 1; done; kill -9 $SRV 2>/dev/null
echo "run script exit $RC $(date -Is) gpu $($Q); server stopped: $(pgrep -x housho-serve > /dev/null && echo NO || echo yes)"
cat $OUT/$JOB/command.txt
[ -e $OUT/$JOB/stats_after.json ] || cp $OUT/$JOB/stats_after_own.json $OUT/$JOB/stats_after.json
python3 scripts/summarize_harbor_job.py $OUT/$JOB > $OUT/$JOB/summary.txt 2>&1; head -c 2000 $OUT/$JOB/summary.txt
python3 scripts/time_budget.py $OUT/$JOB --out $OUT/_analysis 2>&1 | head -n 45 | cut -c1-400
echo "server log lines with error/exception/nan/KV cache is full: $(grep -ciE "error|exception|nan|KV cache is full" $OUT/$JOB/serve.log)"
python3 -I scripts/stall_metrics.py $OUT/$JOB 2>&1 | head -n 30 | cut -c1-300
python3 -I scripts/stall_ab_row.py $OUT/$JOB
python3 -I scripts/kv_usage_from_stats.py $OUT/${JOB}_stats.jsonl
python3 -I scripts/agent_run_health.py $OUT/$JOB $OUT/${JOB}_hostload.txt
echo "end $(date -Is) gpu $($Q)"
