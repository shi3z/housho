#!/bin/bash
# Generates the slot scripts of the repeated cooperative measurements (benchmarks/coop/PROTOCOL.md, addendum 2):
# 6 conditions x 3 arms x 3 repetitions, every arm in its own process started at <= 68 C, the order of the arms
# rotated across the repetitions (1: independent, auto, fork; 2: auto, fork, independent; 3: fork, independent, auto).
# usage: gen_coop_rep.sh <queue dir>
D=${1:?queue dir}
conds=("2048:32:128" "2048:32:2048" "8192:32:128" "8192:32:2048" "16384:8:128" "2048:64:128")
orders=("independent auto fork" "auto fork independent" "fork independent auto")
for r in 1 2 3; do
  ci=0
  for c in "${conds[@]}"; do
    ci=$((ci + 1)); oi=0
    for arm in ${orders[$((r - 1))]}; do
      oi=$((oi + 1))
      f=$D/3zzb9e${r}${ci}${oi}_int_coop_rep_${arm}.sh
      cat > $f <<EOS
#!/bin/bash
# muse-int, COOPERATIVE multi-agent workload (not a Terminal-Bench measurement), repeated measurement:
# repetition $r, condition $c (common:workers:private), arm $arm, position $oi of 3 in this repetition.
# One process, started at <= 68 C; official sampling; GPU sampled every 5 s. At most 20 minutes.
S=/tmp/claude-1000/s/361883821474/scratchpad; W=/home/shi3z/git/housho-muse-int
BIN=\$S/int/bin/coop_bench.v20
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used,power.draw --format=csv,noheader"
OUT=\$W/results/coop/raw/rep$r; mkdir -p \$OUT
G=\$OUT/gpu_${arm}_$(echo $c | tr : _).csv
echo "start \$(date -Is) gpu \$(\$Q)"; sha256sum \$BIN
for i in \$(seq 60); do t=\$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader); [ "\$t" -le 68 ] && break; sleep 10; done; echo "cooled: \$(\$Q)"
export HOUSHO_NATIVE_BATCH=1024 HOUSHO_DECODE_BATCH=128 HOUSHO_NATIVE_KV_GIB=48 HOUSHO_DUP_CENSUS=1 HOUSHO_PREFIX_WAIT=$([ $arm = auto ] && echo 1 || echo 0)
( while true; do nvidia-smi -i 0 --query-gpu=timestamp,temperature.gpu,clocks.sm,power.draw,utilization.gpu,clocks_throttle_reasons.active --format=csv,noheader,nounits; sleep 5; done ) > \$G &
TP=\$!
timeout 900 \$BIN \$M --material \$W/benchmarks/coop/data/material.txt --assignments \$W/benchmarks/coop/data/assignments.json --out-dir \$OUT \\
  --cells $arm:$c 2>&1 | grep -E "COOP|rror|what\(\)|not inside|does not fit|too short" | cut -c1-1400
echo "exit \${PIPESTATUS[0]} \$(date -Is) gpu \$(\$Q)"
kill \$TP 2>/dev/null
python3 -I - \$G <<'PY'
import sys
rows = [[x.strip() for x in l.split(",")] for l in open(sys.argv[1]) if l.count(",") >= 5]
load = [r for r in rows if float(r[4]) >= 50] or rows
t = [float(r[1]) for r in load]; ck = [float(r[2]) for r in load]; p = [float(r[3]) for r in load]
print("GPU under load (utilisation >= 50 %%, %d samples of 5 s): temperature %.0f-%.0f C, clock min %.0f mean %.0f MHz, power mean %.0f max %.0f W, throttle reasons %s"
      % (len(load), min(t), max(t), min(ck), sum(ck) / len(ck), sum(p) / len(p), max(p), " ".join(sorted(set(r[5] for r in load)))))
PY
echo "end \$(date -Is) gpu \$(\$Q)"
EOS
      chmod +x $f
    done
  done
done
ls $D | grep -c 3zzb9e
