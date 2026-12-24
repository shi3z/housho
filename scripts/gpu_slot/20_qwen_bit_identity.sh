#!/bin/bash
# Old model (qwen4exp) through the new GpuModel indirection: native_cuda_profile of branch muse against the untouched
# binary of housho-fast, same arguments and token file; tokens_hash and logits_hash must be equal.
# The old model needs about 70 GiB of VRAM: the script does nothing unless that much is free.
O=/tmp/claude-1000/s/361883821474/scratchpad/muse_slot_out
M=/home/shi3z/models/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf
NEW=/home/shi3z/git/housho-muse/build/native_cuda_profile
OLD=/home/shi3z/git/housho-fast/build/native_cuda_profile
mkdir -p $O
free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
echo "start $(date -Is) free VRAM $free MiB, temperature $(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader)"
if [ "$free" -lt 76000 ]; then echo "BIT_IDENTITY SKIPPED: only $free MiB of VRAM free"; exit 4; fi
awk 'BEGIN { for (i = 0; i < 4096; ++i) print 1000 + (i * 7919 + 13 * int(i / 7)) % 90000 }' > $O/tokens.txt
sha256sum $O/tokens.txt $NEW $OLD
A="--context 2048 --steps 40 --batch 8"
timeout 280 $OLD $M $O/tokens.txt $A > $O/profile_old.txt 2>&1; echo "old exit $? $(date -Is)"
timeout 280 $NEW $M $O/tokens.txt $A > $O/profile_new.txt 2>&1; echo "new exit $? $(date -Is)"
for v in old new; do echo "--- $v"; grep -E "^TOKENS|^SPLIT|^RESULT|total allocated" $O/profile_$v.txt; done
ho=$(grep -o 'tokens_hash [0-9a-f]*' $O/profile_old.txt); hn=$(grep -o 'tokens_hash [0-9a-f]*' $O/profile_new.txt)
lo=$(grep -o 'logits_hash [0-9a-f]*' $O/profile_old.txt); ln=$(grep -o 'logits_hash [0-9a-f]*' $O/profile_new.txt)
if [ -n "$ho" ] && [ "$ho" = "$hn" ] && [ -n "$lo" ] && [ "$lo" = "$ln" ]; then echo "BIT_IDENTITY OK: $ho, $lo in both"; exit 0; fi
echo "BIT_IDENTITY FAILED: old '$ho' '$lo' new '$hn' '$ln'"; exit 1
