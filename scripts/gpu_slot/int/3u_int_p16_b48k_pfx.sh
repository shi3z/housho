#!/bin/bash
# muse-int, REAL AGENTS (development measurement, not an official score): 16 concurrent (8 pilot tasks x 2), context budget 48,000, HOUSHO_PREFIX_WAIT=1; compare with muse_p16 (budget 12,000). Host load (loadavg, CPU idle) every 30 s in <job>_hostload.txt. Hard timeout 3240 s.
S=/tmp/claude-1000/s/361883821474/scratchpad; W=/home/shi3z/git/housho-muse-int
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader"
OUT=results/muse-int/agents; JOB=muse_p16_b48k_pfx
cd $W || exit 1
[ -e $OUT/$JOB/summary.json ] && { echo "$JOB exists: not run again"; exit 0; }
if pgrep -x housho-serve > /dev/null; then echo "a housho-serve is running: not started"; exit 4; fi
if ss -ltn | grep -q ":8191 "; then echo "port 8191 is taken by another program: not started"; exit 5; fi
echo "start $(date -Is) gpu $($Q); docker networks $(docker network ls -q | wc -l), containers $(docker ps -q | wc -l)"
for i in $(seq 1 60); do [ "$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader)" -le 70 ] && break; sleep 10; done
sha256sum $S/int/bin_serve7/housho-serve
mkdir -p $OUT; ( while true; do echo "$(date +%s) load $(cut -d" " -f1-3 /proc/loadavg) idle $(vmstat 1 2 | tail -1 | awk '{print $15}')"; sleep 29; done ) > $OUT/${JOB}_hostload.txt 2>/dev/null &
HL=$!
export HOUSHO_PREFIX_WAIT=1
export HOUSHO_NATIVE_BATCH=1024 HOUSHO_NATIVE_KV_GIB=48 HOUSHO_MUSE_KV_RING=1
BIN=$S/int/bin_serve7 PORT=8191 OUT_LADDER=$OUT JOB=$JOB SEQS=48 CTX=65536 SNAPSHOTS=4 EXPERIENCE=$OUT/$JOB/experience HARBOR_MODEL=housho/muse-glimmer-1.5-30b-int4-q4_k \
  OPTIONS='{"token_budget":20000,"context_budget":48000,"context_budget_max":48000,"compact_target":0.25,"stable_prefix":true}' SERVE_ARGS="--prefill-chunk 1024" timeout -s INT 3240 scripts/run_terminal_bench.sh $M pilot D 16 2
kill $HL 2>/dev/null
RC=$?; grep -q muse-glimmer $OUT/$JOB/stats_before.json || echo "WRONG SERVER: stats_before.json is not from a Muse housho-serve"
echo "run script exit $RC $(date -Is) gpu $($Q)"
if pgrep -x housho-serve > /dev/null; then echo "server still up: stopping it"; pkill -x housho-serve; sleep 5; fi
echo "docker after: networks $(docker network ls -q | wc -l), containers $(docker ps -q | wc -l)"
cat $OUT/$JOB/command.txt
python3 scripts/summarize_harbor_job.py $OUT/$JOB > $OUT/$JOB/summary.txt 2>&1; head -c 2600 $OUT/$JOB/summary.txt
python3 -I scripts/agent_reasoning_report.py $OUT/$JOB --json $OUT/$JOB/reasoning.json
python3 scripts/time_budget.py $OUT/$JOB --out $OUT/_analysis 2>&1 | head -n 45 | cut -c1-400
grep -ciE "error|exception|nan" $OUT/$JOB/serve.log; tail -n 4 $OUT/$JOB/serve.log | cut -c1-300
echo "end $(date -Is) gpu $($Q)"
python3 -I scripts/stall_metrics.py $OUT/$JOB 2>&1 | head -n 40 | cut -c1-300
awk '{l+=$3; i+=$NF; n++; if ($3>m) m=$3} END {printf "host load: mean loadavg(1m) %.1f, max %.1f, mean CPU idle %.0f %% (%d samples, 24 cores)\n", l/n, m, i/n, n}' $OUT/${JOB}_hostload.txt
