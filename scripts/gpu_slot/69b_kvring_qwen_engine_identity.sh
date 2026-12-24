#!/bin/bash
# Old model through housho::Engine with the generalised KvManager of branch muse-kv: vcm3_engine_check against the
# untouched binary of housho-fast. 16 agents on 8 state seats: tokens and the 8 largest logits of every generated
# position (hashed per agent and turn) must be identical. Needs ~70 GiB.
O=/tmp/claude-1000/s/361883821474/scratchpad/kvring/old
M=/home/shi3z/models/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf
NEW=/tmp/claude-1000/s/361883821474/scratchpad/kvring/bin/vcm3_engine_check
OLD=/home/shi3z/git/housho-fast/build/vcm3_engine_check
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader"
free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
echo "start $(date -Is) free VRAM $free MiB, gpu $($Q)"
if [ "$free" -lt 76000 ]; then echo "ENGINE_IDENTITY SKIPPED: only $free MiB of VRAM free"; exit 4; fi
sha256sum $NEW $OLD
A="--agents 16 --rounds 2 --gen 24"
rm -f $O/engine_old.agents $O/engine_new.agents
HOUSHO_STATE_SEATS=8 timeout 280 $OLD $M $A --out $O/engine_old.agents > $O/engine_old.txt 2>&1; eo=$?; echo "old exit $eo $(date -Is)"
HOUSHO_STATE_SEATS=8 timeout 280 $NEW $M $A --out $O/engine_new.agents > $O/engine_new.txt 2>&1; en=$?; echo "new exit $en $(date -Is)"
for v in old new; do echo "--- $v"; grep -E "^VCM3ENGINE_RESULT|^VCM3ENGINE_TRANSFER" $O/engine_$v.txt | cut -c1-600; tail -2 $O/engine_$v.txt | cut -c1-300; done
lines=$(wc -l < $O/engine_old.agents 2>/dev/null); differ=$(diff $O/engine_old.agents $O/engine_new.agents | grep -c '^<')
echo "end $(date -Is) gpu $($Q)"
if [ "$eo$en" = 00 ] && [ -n "$lines" ] && [ "$lines" -gt 0 ] && cmp -s $O/engine_old.agents $O/engine_new.agents; then echo "ENGINE_IDENTITY OK: $lines agent-turns identical"; exit 0; fi
echo "ENGINE_IDENTITY FAILED: $lines lines, $differ differ, exits $eo $en"; exit 1
