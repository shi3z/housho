#!/bin/bash
# The native tokenizer on a Muse Glimmer GGUF (pre-tokenizer inkling2) against the ids of the reference tokenizer
# (tests/data/tokenizer_muse/*.ids, made by scripts/gen_muse_tokenizer_cases.py). CPU only.
#   scripts/check_tokenizer_muse.sh model.gguf [build dir] [case dir]
M=$1; B=${2:-build}; D=${3:-tests/data/tokenizer_muse}; T=$(mktemp -d); fail=0
for f in "$D"/*.txt; do
  n=$(basename "$f" .txt)
  "$B"/native_tokenize "$M" "$f" --special --bos --roundtrip > $T/nat 2>/dev/null; rc=$?
  nd=$(diff "$D/$n.ids" $T/nat | grep -c '^[<>]')
  printf "%-18s reference %6d tokens, native %6d, differing %4d, round trip %s\n" "$n" $(wc -l < "$D/$n.ids") $(wc -l < $T/nat) $nd $([ $rc = 0 ] && echo exact || echo "DIFFERS (rc $rc)")
  [ "$nd" = 0 ] && [ $rc = 0 ] || fail=1
done
rm -rf $T
[ $fail = 0 ] && echo "TOKENIZER_MUSE OK" || echo "TOKENIZER_MUSE FAILED"
exit $fail
