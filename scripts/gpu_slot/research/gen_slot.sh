#!/bin/bash
# Generates one GPU slot script of the Parallel Web Research benchmark (benchmarks/research/PROTOCOL.md).
#   gen_slot.sh <queue dir> <slot name, e.g. 701_research_smoke> <cells> [base port] [timeout s] [extra research_bench arguments ...]
# The slot: own corpus server on loopback ports (checked free, checked that the answering server is this slot's),
# waits a bounded time for <= 68 C, samples the GPU every 2 s, one research_bench process (one model load), scores the
# cells mechanically, stops the corpus server. BIN / MODEL can be overridden (dry run: BIN=.../research_bench_mock).
# SECOND="<arguments>" at generation time adds a second process in the slot (e.g. '--meta $OUT/meta.json --cells
# share_dedup:4 --plan model'), THIRD one that writes to $OUT/live (the live-web run: never scored, never mixed).
D=${1:?queue dir}; NAME=${2:?name}; CELLS=${3:?cells}; PORT=${4:-18410}; TMO=${5:-900}; shift 5 2>/dev/null || shift $#
EXTRA="$*"
cat > "$D/$NAME.sh" <<EOS
#!/bin/bash
# parallel-research lane 7: REPRODUCIBLE kind (fixed corpus on loopback), cells $CELLS $EXTRA
# Not a Terminal-Bench measurement. Official sampling. One process; at most $TMO s for the cells.
set -u
S=/tmp/claude-1000/s/361883821474/scratchpad; W=/home/shi3z/git/housho-research
BIN=\${BIN:-\$S/research/bin/research_bench.cur}
M=\${MODEL:-/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf}
OUT=\$S/research/raw/$NAME; mkdir -p \$OUT \$S/research/csv
PORT=$PORT
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used,power.draw --format=csv,noheader"
echo "start \$(date -Is) gpu \$(\$Q)"; sha256sum \$BIN | cut -c1-80
for p in \$(seq \$PORT \$((PORT + 5))); do if (exec 3<>/dev/tcp/127.0.0.1/\$p) 2>/dev/null; then echo "port \$p is in use: slot not run"; exit 2; fi; done
python3 -B \$W/benchmarks/research/corpus_server.py --base-port \$PORT --questions \$OUT/meta.json --latency \${LATENCY:-0.3,1.5} --log \$OUT/access.jsonl > \$OUT/corpus.log 2>&1 &
CP=\$!
for i in \$(seq 1 50); do grep -q "corpus server ready" \$OUT/corpus.log 2>/dev/null && break; kill -0 \$CP 2>/dev/null || break; sleep 0.2; done
if ! kill -0 \$CP 2>/dev/null || ! curl -s -m 5 --noproxy '*' http://127.0.0.1:\$PORT/__stats | grep -q '"counts"'; then echo "the corpus server did not start (or another server answers): slot not run"; kill \$CP 2>/dev/null; exit 2; fi
for i in \$(seq \${COOL_TRIES:-24}); do t=\$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader); [ "\$t" -le 68 ] && break; sleep 10; done; echo "cooled: \$(\$Q)"
export HOUSHO_NATIVE_BATCH=1024 HOUSHO_DECODE_BATCH=128 HOUSHO_NATIVE_KV_GIB=\${KV_GIB:-48}
G=\$OUT/gpu.csv
( while true; do nvidia-smi -i 0 --query-gpu=timestamp,temperature.gpu,clocks.sm,power.draw,utilization.gpu,memory.used,clocks_throttle_reasons.active --format=csv,noheader,nounits; sleep 2; done ) > \$G &
TP=\$!
timeout $TMO \$BIN \$M --meta \$OUT/meta.json --out-dir \$OUT --cells $CELLS $EXTRA 2>&1 | grep -E "RESEARCH|rror|what\(\)|terminate" | cut -c1-900
echo "exit \${PIPESTATUS[0]} \$(date -Is) gpu \$(\$Q)"
$( [ -n "${SECOND:-}" ] && echo "timeout ${SECOND_TMO:-300} \$BIN \$M --out-dir \$OUT $SECOND 2>&1 | grep -E \"RESEARCH|rror|what\\(\\)|terminate\" | cut -c1-900; echo \"second exit \${PIPESTATUS[0]} \$(date -Is) gpu \$(\$Q)\"" )
$( [ -n "${THIRD:-}" ] && echo "timeout ${THIRD_TMO:-300} \$BIN \$M --out-dir \$OUT/live $THIRD 2>&1 | grep -E \"RESEARCH|rror|what\\(\\)|terminate\" | cut -c1-900; echo \"third exit \${PIPESTATUS[0]} \$(date -Is) gpu \$(\$Q)\"" )
kill \$TP 2>/dev/null
kill \$CP 2>/dev/null; wait \$CP 2>/dev/null
ls \$OUT/*_N*.json > /dev/null 2>&1 && python3 -B \$W/benchmarks/research/score.py --meta \$OUT/meta.json --label $NAME --csv \$S/research/csv/$NAME.csv \$OUT/*_N*.json
python3 -I - \$G <<'PY'
import sys
rows = [[x.strip() for x in l.split(",")] for l in open(sys.argv[1]) if l.count(",") >= 6]
load = [r for r in rows if float(r[4]) >= 50] or rows
if load:
    t = [float(r[1]) for r in load]; ck = [float(r[2]) for r in load]; p = [float(r[3]) for r in load]; u = [float(r[4]) for r in rows]; m = [float(r[5]) for r in rows]
    print("GPU under load (utilisation >= 50 %%, %d of %d samples of 2 s): temperature %.0f-%.0f C, clock min %.0f mean %.0f MHz, power mean %.0f max %.0f W, utilisation mean over the slot %.0f %%, memory max %.0f MiB, throttle reasons %s"
          % (len(load), len(rows), min(t), max(t), min(ck), sum(ck) / len(ck), sum(p) / len(p), max(p), sum(u) / len(u), max(m), " ".join(sorted(set(r[6] for r in load)))))
PY
echo "end \$(date -Is) gpu \$(\$Q)"
EOS
chmod +x "$D/$NAME.sh"
echo "$D/$NAME.sh"
