#!/bin/bash
L=/tmp/claude-1000/s/361883821474/scratchpad/gpu_slot.done/3zzb9e35z_int_prec_identity2.sh.log; [ "$(grep -c "default EQUAL to muse-int" $L 2>/dev/null)" = 3 ] || { echo "identity guard of the default arm on this binary missing or failed: not started"; exit 6; }
# muse-int, REAL AGENTS (development measurement, not an official score): precision PILOT, arm C, seed 1101, binary b2 (docs/muse-precision-ab-protocol.md, amendment 4)
# 8 concurrent, 8 pilot tasks x 1, context budget 48000, server bin_prec2, HOUSHO_PREFIX_WAIT=1, ring on (default).
# Official task definitions, limits and verifiers unchanged. Host load / memory every 30 s, /v1/stats every 30 s,
# step log. Hard timeout 3240 s (stated: longer than 20 minutes).
S=/tmp/claude-1000/s/361883821474/scratchpad; W=/home/shi3z/git/housho-muse-int
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader"
OUT=results/muse-int/precision; JOB=muse_prec_p8_C_s1101_b2
cd $W || exit 1
[ -e $OUT/$JOB/summary.json ] && { echo "$JOB exists: not run again"; exit 0; }
if pgrep -x housho-serve > /dev/null; then echo "a housho-serve is running: not started"; exit 4; fi
if ss -ltn | grep -q ":8191 "; then echo "port 8191 is taken by another program: not started"; exit 5; fi
echo "start $(date -Is) gpu $($Q); docker networks $(docker network ls -q | wc -l), containers $(docker ps -q | wc -l); memory available $(awk '/MemAvailable/ {printf "%.1f", $2/1048576}' /proc/meminfo) GB; inotify instances limit $(cat /proc/sys/fs/inotify/max_user_instances)"
for i in $(seq 1 60); do [ "$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader)" -le 68 ] && break; sleep 10; done
echo "cooled: $($Q)"; sha256sum $S/int/bin_prec2/housho-serve
mkdir -p $OUT
( while true; do echo "$(date +%s) load $(cut -d" " -f1-3 /proc/loadavg) idle $(vmstat 1 2 | tail -1 | awk '{print $15}') memfree_gb $(awk '/MemAvailable/ {printf "%.1f", $2/1048576}' /proc/meminfo) containers $(docker ps -q | wc -l)"; sleep 28; done ) > $OUT/${JOB}_hostload.txt 2>/dev/null &
HL=$!
( while true; do nvidia-smi -i 0 --query-gpu=memory.used,temperature.gpu,clocks.sm --format=csv,noheader,nounits; sleep 30; done ) > $OUT/${JOB}_gpu.csv 2>/dev/null &
GS=$!
( while true; do sleep 30; curl -sf -m 5 http://127.0.0.1:8191/v1/stats 2>/dev/null | tr -d '\n'; echo; done ) > $OUT/${JOB}_stats.jsonl 2>/dev/null &
SL=$!
export HOUSHO_PREFIX_WAIT=1 HOUSHO_DUP_CENSUS=1 HOUSHO_MUSE_STEP_STATS=1 HOUSHO_STEP_LOG=$W/$OUT/${JOB}_steps.txt
export HOUSHO_NATIVE_BATCH=1024 HOUSHO_NATIVE_KV_GIB=54 HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_KV_LO8=0-27
BIN=$S/int/bin_prec2 PORT=8191 OUT_LADDER=$OUT JOB=$JOB SEQS=48 CTX=65536 SNAPSHOTS=4 EXPERIENCE=$OUT/$JOB/experience HARBOR_MODEL=housho/muse-glimmer-1.5-30b-int4-q4_k \
  OPTIONS='{"token_budget":20000,"context_budget":48000,"context_budget_max":48000,"compact_target":0.25,"stable_prefix":true,"seed":1101}' SERVE_ARGS="--prefill-chunk 1024" timeout -s INT 3240 scripts/run_terminal_bench.sh $M pilot D 8 1
RC=$?
kill $HL $SL $GS 2>/dev/null
echo "peak VRAM $(sort -n $OUT/${JOB}_gpu.csv | tail -1 | cut -d, -f1) MiB, max temperature $(cut -d, -f2 $OUT/${JOB}_gpu.csv | sort -n | tail -1) C, min clock $(cut -d, -f3 $OUT/${JOB}_gpu.csv | sort -n | head -1) MHz"
grep -q muse-glimmer $OUT/$JOB/stats_before.json || echo "WRONG SERVER: stats_before.json is not from a Muse housho-serve"
echo "run script exit $RC $(date -Is) gpu $($Q)"
if pgrep -x housho-serve > /dev/null; then echo "server still up: stopping it"; pkill -x housho-serve; sleep 5; fi
echo "docker after: networks $(docker network ls -q | wc -l), containers $(docker ps -q | wc -l)"
cat $OUT/$JOB/command.txt
python3 scripts/summarize_harbor_job.py $OUT/$JOB > $OUT/$JOB/summary.txt 2>&1; head -c 2200 $OUT/$JOB/summary.txt
python3 -I scripts/agent_reasoning_report.py $OUT/$JOB --json $OUT/$JOB/reasoning.json | head -n 12
python3 scripts/time_budget.py $OUT/$JOB --out $OUT/_analysis 2>&1 | head -n 45 | cut -c1-400
echo "server log lines with error/exception/nan/KV cache is full: $(grep -ciE "error|exception|nan|KV cache is full" $OUT/$JOB/serve.log)"; tail -n 3 $OUT/$JOB/serve.log | cut -c1-300
python3 -I scripts/stall_metrics.py $OUT/$JOB 2>&1 | head -n 40 | cut -c1-300
python3 -I scripts/stall_ab_row.py $OUT/$JOB
python3 -I scripts/kv_usage_from_stats.py $OUT/${JOB}_stats.jsonl
python3 -I scripts/prefill_gap.py $OUT/${JOB}_stats.jsonl 2>&1 | head -n 24 | cut -c1-330
python3 -I scripts/agent_run_health.py $OUT/$JOB $OUT/${JOB}_hostload.txt
echo "end $(date -Is) gpu $($Q)"
