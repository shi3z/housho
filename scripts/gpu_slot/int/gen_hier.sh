#!/bin/bash
# Generates the slot scripts of PROTOCOL.md addenda 4 and 5 (hier_bench). usage: gen_hier.sh <out dir>
# Each run is its own process started at <= 68 C with the GPU sampled every 5 s.
D=${1:?out dir}
head() { # file, title, minutes
cat > $1 <<EOS
#!/bin/bash
# muse-int, COOPERATIVE workload (not Terminal-Bench): $2
# benchmarks/coop/PROTOCOL.md addenda 4 / 5. Every run its own process from <= 68 C. Stated: up to $3 minutes.
S=/tmp/claude-1000/s/361883821474/scratchpad; W=/home/shi3z/git/housho-muse-int
BIN=\$S/int/bin/hier_bench.v24
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used,power.draw --format=csv,noheader"
OUT=\$W/results/coop/raw/hierscale; mkdir -p \$OUT
echo "start \$(date -Is) gpu \$(\$Q)"; sha256sum \$BIN
export HOUSHO_NATIVE_BATCH=1024 HOUSHO_DECODE_BATCH=128 HOUSHO_NATIVE_KV_GIB=48
run() { # tag, timeout, args...
  local tag=\$1 to=\$2; shift 2
  for i in \$(seq 60); do t=\$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader); [ "\$t" -le 68 ] && break; sleep 10; done; echo "\$tag: cooled: \$(\$Q)"
  ( while true; do nvidia-smi -i 0 --query-gpu=timestamp,temperature.gpu,clocks.sm,power.draw,utilization.gpu,clocks_throttle_reasons.active,memory.used --format=csv,noheader,nounits; sleep 5; done ) > \$OUT/\$tag.gpu.csv &
  local tp=\$!
  timeout \$to \$BIN \$M --material \$W/benchmarks/coop/data/material.txt --out \$OUT/\$tag.json "\$@" 2>&1 | grep -E "HIER|^  |^    |rror|what\(\)" | cut -c1-1200
  echo "\$tag: exit \${PIPESTATUS[0]} \$(date -Is) gpu \$(\$Q)"
  kill \$tp 2>/dev/null
  python3 -I - \$OUT/\$tag.gpu.csv \$tag <<'PY'
import sys
rows = [[x.strip() for x in l.split(",")] for l in open(sys.argv[1]) if l.count(",") >= 5]
load = [r for r in rows if float(r[4]) >= 50] or rows
if load:
    t = [float(r[1]) for r in load]; ck = [float(r[2]) for r in load]; p = [float(r[3]) for r in load]
    print("%s: GPU under load (%d samples of 5 s): temperature %.0f-%.0f C, clock min %.0f mean %.0f MHz, power mean %.0f max %.0f W, throttle reasons %s"
          % (sys.argv[2], len(load), min(t), max(t), min(ck), sum(ck) / len(ck), sum(p) / len(p), max(p), " ".join(sorted(set(r[5] for r in load)))))
PY
}
EOS
}
C="--levels 2048,8192,4096 --branch 1,1,2"
# A: fit estimate default, mixed workload (order on, off, off, on)
f=$D/3zzbe1_int_fitcap_mixed16k.sh; head $f "fit estimate default: mixed short / long (16K) workload, on against off" 40
for r in on1:1 off1:0 off2:0 on2:1; do echo "HOUSHO_MUSE_KV_FIT_CAP=${r##*:} run mixed16k_${r%%:*} 500 --mode mixed --workers 32 --long-every 4 --long 16384 --short 512 --max-tokens 128" >> $f; done
f=$D/3zzbe2_int_fitcap_mixed32k.sh; head $f "fit estimate default: mixed short / long (32K) workload, on against off" 40
for r in on1:1 off1:0 off2:0 on2:1; do echo "HOUSHO_MUSE_KV_FIT_CAP=${r##*:} run mixed32k_${r%%:*} 500 --mode mixed --workers 32 --long-every 8 --long 32768 --short 512 --max-tokens 128" >> $f; done
# C: dynamic groups
f=$D/3zzbe3_int_hier_dynamic.sh; head $f "dynamic groups: strict page-table check, identity against uncached" 20
echo "HOUSHO_MUSE_KV_CHECK=1 run dynamic_check 500 --mode dynamic --max-tokens 128" >> $f
echo "run dynamic_plain 400 --mode dynamic --max-tokens 128" >> $f
# B main conditions, 3 repetitions, rotated order
M1=("hier flat auto uncached" "flat auto uncached hier" "auto uncached hier flat")
for r in 1 2 3; do
  f=$D/3zzbf${r}y_int_hier_main_r${r}a.sh; head $f "hierarchy scaling, MAIN conditions, repetition $r of 3: centre cell, 4 arms" 45
  for arm in ${M1[$((r - 1))]}; do echo "run r${r}_centre_$arm 1000 --mode tree --arm $arm $C --workers 32" >> $f; done
  f=$D/3zzbf${r}z_int_hier_main_r${r}b.sh; head $f "hierarchy scaling, MAIN conditions, repetition $r of 3: 128 workers (hier, auto); depth 8 against 1" 25
  if [ $r = 2 ]; then o="auto hier"; else o="hier auto"; fi
  for arm in $o; do echo "run r${r}_n128_$arm 600 --mode tree --arm $arm $C --workers 128" >> $f; done
  if [ $r = 2 ]; then o="1 8"; else o="8 1"; fi
  for d in $o; do
    [ $d = 1 ] && lv="14336" || lv="1792,1792,1792,1792,1792,1792,1792,1792"
    echo "run r${r}_depth${d}_hier 600 --mode tree --arm hier --levels $lv --branch 1 --workers 32" >> $f
  done
done
# B star, single runs
f=$D/3zzbf4y_int_hier_star_workers.sh; head $f "hierarchy scaling, star: workers 8-256 (single runs)" 60
for n in 8 16 64 256; do for arm in hier auto; do echo "run w${n}_$arm 900 --mode tree --arm $arm $C --workers $n" >> $f; done; done
for n in 8 16 64; do echo "run w${n}_flat 900 --mode tree --arm flat $C --workers $n" >> $f; done
for n in 8 16; do echo "run w${n}_uncached 900 --mode tree --arm uncached $C --workers $n" >> $f; done
f=$D/3zzbf5y_int_hier_star_depth_len.sh; head $f "hierarchy scaling, star: depth 2-4, common / group / private lengths (single runs)" 80
echo "run depth2_hier 600 --mode tree --arm hier --levels 7168,7168 --branch 1 --workers 32" >> $f
echo "run depth3_hier 600 --mode tree --arm hier --levels 4779,4779,4778 --branch 1 --workers 32" >> $f
echo "run depth4_hier 600 --mode tree --arm hier --levels 3584,3584,3584,3584 --branch 1 --workers 32" >> $f
for l1 in 8192 16384; do for arm in hier flat; do echo "run common${l1}_$arm 900 --mode tree --arm $arm --levels $l1,8192,4096 --branch 1,1,2 --workers 32" >> $f; done; done
for g in 1024 16384; do for arm in hier flat; do echo "run group${g}_$arm 1100 --mode tree --arm $arm --levels 2048,8192,$g --branch 1,1,2 --workers 32" >> $f; done; done
for p in 512 2048; do for arm in hier flat; do echo "run private${p}_$arm 900 --mode tree --arm $arm $C --workers 32 --private $p" >> $f; done; done
for f in $D/3zzbe[123]_int_*.sh $D/3zzbf[1-5][yz]_int_hier_*.sh; do echo 'echo "end $(date -Is) gpu $($Q)"' >> $f; chmod +x $f; bash -n $f || echo "SYNTAX $f"; done
ls $D | grep -E "3zzbe[123]_|3zzbf[1-5][yz]_"
