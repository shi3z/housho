#!/bin/bash
# Compares the native tokenizer with the reference backend's on every *.txt of a directory,
# with and without parsing of special tokens, and checks decode(encode(text)) == text.
#   scripts/check_tokenizer.sh model.gguf dir
M=$1; D=$2; T=$(mktemp -d)
for f in "$D"/*.txt; do for sp in plain special; do
  if [ $sp = special ]; then REF_PARSE_SPECIAL=1 build-hb/ref_tokenize "$M" "$f" > $T/ref 2>/dev/null; build-native/native_tokenize "$M" "$f" --special --roundtrip > $T/nat 2>/dev/null; rc=$?
  else build-hb/ref_tokenize "$M" "$f" > $T/ref 2>/dev/null; build-native/native_tokenize "$M" "$f" --roundtrip > $T/nat 2>/dev/null; rc=$?; fi
  printf "%-22s %-8s reference %6d tokens, native %6d, differing %4d, round trip %s\n" "$(basename "$f" .txt)" $sp $(wc -l < $T/ref) $(wc -l < $T/nat) $(diff $T/ref $T/nat | grep -c '^[<>]') $([ $rc = 0 ] && echo exact || echo DIFFERS)
done; done
