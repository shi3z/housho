#!/bin/bash
# Generates one GPU slot script of the hierarchical cells (benchmarks/research/PROTOCOL.md, addendum 1).
#   gen_hier_slot.sh <queue dir> <slot name> "<cell> <cell> ..." [base port] [timeout per process s] [extra research_bench arguments ...]
# Every cell (arm:N:rep:A) is its OWN process: waits a bounded time for <= 68 C, loads the model, runs the cell, with
# nvidia-smi sampled every 2 s into a file of its own. Then the cells are scored mechanically.
# IDENTITY=1 at generation time: the cells run with --greedy --stable and the strict K/V checks, a first process runs
# --lifecheck, and identity.py compares the arms with the uncached one. BIN / MODEL can be overridden at run time.
# DYNCHECK=1 at generation time (addendum 2): the strict K/V checks are on for the whole slot (official sampling
# unless IDENTITY=1) and a first process runs --dyncheck. BINV=v5 at generation time selects the frozen binary.
D=${1:?queue dir}; NAME=${2:?name}; CELLS=${3:?cells}; PORT=${4:-18430}; TMO=${5:-600}; shift 5 2>/dev/null || shift $#
EXTRA="$*"
ID=${IDENTITY:-0}; DC=${DYNCHECK:-0}; BINV=${BINV:-v4}
cat > "$D/$NAME.sh" <<EOS
#!/bin/bash
# parallel-research lane 7: hierarchical prefix sharing, REPRODUCIBLE kind (fixed corpus on loopback). Cells: $CELLS $EXTRA
# Not a Terminal-Bench measurement. One process per cell, each from <= 68 C; at most $TMO s per process.$( [ $ID = 1 ] && echo " IDENTITY: greedy, strict K/V checks." || echo " Official sampling." )
set -u
S=/tmp/claude-1000/s/361883821474/scratchpad; W=/home/shi3z/git/housho-research
BIN=\${BIN:-\$S/research/bin/research_bench.$BINV}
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
export HOUSHO_NATIVE_BATCH=1024 HOUSHO_DECODE_BATCH=128 HOUSHO_NATIVE_KV_GIB=\${KV_GIB:-48}
$( [ $ID = 1 -o $DC = 1 ] && echo "export HOUSHO_MUSE_KV_CHECK=1 HOUSHO_KV_POISON=1" )
: > \$S/research/csv/${NAME}_gpu.csv
run() {   # label, arguments of research_bench
  local label=\$1; shift
  for i in \$(seq \${COOL_TRIES:-45}); do t=\$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader); [ "\$t" -le 68 ] && break; sleep 10; done
  echo "cooled (\$label): \$(\$Q) \$(date -Is)"
  local G=\$OUT/gpu_\$label.csv
  ( while true; do nvidia-smi -i 0 --query-gpu=timestamp,temperature.gpu,clocks.sm,power.draw,utilization.gpu,memory.used,clocks_throttle_reasons.active --format=csv,noheader,nounits; sleep 2; done ) > \$G &
  local TP=\$!
  timeout $TMO \$BIN \$M --meta \$OUT/meta.json --out-dir \$OUT "\$@" 2>&1 | grep -E "RESEARCH|LIFECHECK|DYNCHECK|rror|what\(\)|terminate|kv check" | cut -c1-1000
  echo "exit \${PIPESTATUS[0]} (\$label) \$(date -Is) gpu \$(\$Q)"
  kill \$TP 2>/dev/null; wait \$TP 2>/dev/null
  python3 -I - \$G \$label \$S/research/csv/${NAME}_gpu.csv <<'PY'
import sys
rows = [[x.strip() for x in l.split(",")] for l in open(sys.argv[1]) if l.count(",") >= 6]
load = [r for r in rows if float(r[4]) >= 50] or rows
if load:
    t = [float(r[1]) for r in load]; ck = [float(r[2]) for r in load]; p = [float(r[3]) for r in load]
    thr = " ".join(sorted(set(r[6] for r in load)))
    print("GPU %s under load (utilisation >= 50 %%, %d of %d samples of 2 s): start %s C, temperature %.0f-%.0f C, clock min %.0f mean %.0f MHz, power mean %.0f max %.0f W, throttle reasons %s"
          % (sys.argv[2], len(load), len(rows), rows[0][1], min(t), max(t), min(ck), sum(ck) / len(ck), sum(p) / len(p), max(p), thr))
    open(sys.argv[3], "a").write("%s,%s,%.0f,%.0f,%.0f,%.0f,%.0f,%.0f,%s\n" % (sys.argv[2], rows[0][1], min(t), max(t), min(ck), sum(ck) / len(ck), sum(p) / len(p), max(p), thr))
PY
}
$( [ $ID = 1 ] && echo "run lifecheck --lifecheck" )
$( [ $DC = 1 ] && echo "run dyncheck --dyncheck" )
for c in $CELLS; do run \$(echo \$c | tr ':' '_') --cells \$c $( [ $ID = 1 ] && echo "--greedy --stable" ) $EXTRA; done
kill \$CP 2>/dev/null; wait \$CP 2>/dev/null
ls \$OUT/*_N*.json > /dev/null 2>&1 && python3 -B \$W/benchmarks/research/score.py --meta \$OUT/meta.json --label $NAME --csv \$S/research/csv/$NAME.csv \$OUT/*_N*.json
$( [ $ID = 1 ] && echo "for r in \$OUT/uncached_area_N*_greedy.json; do b=\$(basename \$r | sed 's/^uncached_area//'); python3 -B \$W/benchmarks/research/identity.py --ref \$r \$(ls \$OUT/flat_area\$b \$OUT/hier\$b \$OUT/auto_area\$b \$OUT/auto_area_plain\$b 2>/dev/null); done" )
echo "end \$(date -Is) gpu \$(\$Q)"
EOS
chmod +x "$D/$NAME.sh"
echo "$D/$NAME.sh"
