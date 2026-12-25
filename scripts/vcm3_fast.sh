#!/bin/bash
# State seats (VCM3) together with the kernel switches and the step graph: 32 seats, 64 / 128 / 256 logical agents.
#   scripts/vcm3_fast.sh <build dir> <model.gguf> <out dir>
# Three configurations of ONE binary: default (no switch), all (five kernel switches + own compute stream),
# graph (all + HOUSHO_GRAPH=1). First the small checks with everything on (share check, page stress with NaN in
# unwritten rows); the engine runs only start if they pass. Each configuration runs scripts/vcm3_engine.sh (identity
# against its own reference); then the tokens and logits of all configurations are compared with each other.
B=$1; M=$2; O=$3; mkdir -p $O
ALL="HOUSHO_Q8_NB=auto HOUSHO_GDN_DIRECT=4 HOUSHO_ROUTER_NT=auto HOUSHO_MOE_GROUP_SCAN=1 HOUSHO_IDX_BUCKET=64 HOUSHO_STREAM=1"
cool() { while [ "$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader)" -gt 65 ]; do sleep 30; done; }
env $ALL HOUSHO_GRAPH=1 $B/vcm3_share_check $M > $O/share_graph.txt 2>&1; echo $? > $O/share_graph.exit
env $ALL HOUSHO_GRAPH=1 $B/native_kv_stress $M --layers 12 --seed 9 --ops 1500 --host 1 --abort 1 --slots 8 --pool-contexts 2 --maxlen 4096 --poison 1 > $O/stress_graph.txt 2>&1; echo $? > $O/stress_graph.exit
[ "$(cat $O/share_graph.exit)" = 0 ] && [ "$(cat $O/stress_graph.exit)" = 0 ] || { echo "small checks failed: not started" | tee $O/NOT_STARTED; exit 3; }
for C in default all graph; do
    cool
    case $C in default) E="";; all) E="$ALL";; graph) E="$ALL HOUSHO_GRAPH=1";; esac
    env $E scripts/vcm3_engine.sh $B $M $O/$C > $O/$C.log 2>&1
done
for f in $O/default/*.agents; do n=$(basename $f)
    for C in all graph; do cmp -s $f $O/$C/$n && echo "SAME $C $n" || echo "DIFFERENT $C $n"; done
done > $O/cross_config.txt
echo VCM3_FAST_DONE >> $O/cross_config.txt
