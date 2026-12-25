#!/usr/bin/env python3
"""Precision study, stage 2: writes a self-contained slot script that runs a list of arms of one prompt with
tests/muse_diag_dump (final residual dumped, hash of all logits).
  make_arm_slot.py <slot name> <binary tag> <seconds per arm> <prompt>:<set> [...] > scripts/prec/slots/<slot name>.sh
Sets (arms are environment lists; J = joined split products; names are directories under $P/runs/<prompt>/):
  loo     the high-precision arm with ONE group of four layers (4g .. 4g+3) left at the default precision
  kvloo / kvloo16 / linloo   as loo, for the K/V format alone (the group int16 / float16) and the products alone
  cls     product classes and K/V planes: which part of the high-precision arm is needed
  file:PATH  arms listed in a file, one per line: name ENV=.. ENV=.."""
import sys

name, tag, secs = sys.argv[1:4]
SETS = [a.split(":", 1) for a in sys.argv[4:]]          # prompt:kind ...

J = "HOUSHO_MUSE_TC_SPLIT_FORM=joined"
N = 52


def lay(pred):
    """layers as a-b+c-d"""
    ls = [l for l in range(N) if pred(l)]
    out, i = [], 0
    while i < len(ls):
        j = i
        while j + 1 < len(ls) and ls[j + 1] == ls[j] + 1:
            j += 1
        out.append(f"{ls[i]}-{ls[j]}" if j > i else f"{ls[i]}")
        i = j + 1
    return "+".join(out)


def arm(split, lo, terms=None, i16=None):
    e = [J]
    if i16:
        e.append("HOUSHO_MUSE_KV_I16=" + i16)
    if split:
        e.append("HOUSHO_MUSE_TC_SPLIT=" + split)
    if lo:
        e.append("HOUSHO_MUSE_KV_LO=" + lo)
    if terms:
        e.append("HOUSHO_MUSE_KV_LO_TERMS=" + terms)
    return " ".join(e)


glob = lambda l: l % 4 == 3


def make(kind):
    arms = []
    if kind == "loo":
        for g in range(13):
            a, b = 4 * g, 4 * g + 3
            arms.append((f"loo_g{g:02d}", arm(f"all,-all@{a}-{b},head", lay(lambda l: not a <= l <= b))))
    elif kind == "kvloo":      # products split everywhere; K/V two planes everywhere except ONE group, which is int16 (kvloo) / float16 (kvloo16)
        for g in range(13):
            a, b = 4 * g, 4 * g + 3
            arms.append((f"kvloo_g{g:02d}", arm("all", lay(lambda l: not a <= l <= b), i16=f"{a}-{b}")))
    elif kind == "kvloo16":
        for g in range(13):
            a, b = 4 * g, 4 * g + 3
            arms.append((f"kvloo16_g{g:02d}", arm("all", lay(lambda l: not a <= l <= b))))
    elif kind == "linloo":     # K/V two planes everywhere; products split everywhere except in ONE group
        for g in range(13):
            a, b = 4 * g, 4 * g + 3
            arms.append((f"linloo_g{g:02d}", arm(f"all,-all@{a}-{b},head", "all")))
    elif kind == "cls":
        arms += [
            ("c_attn", arm("q,k,v,gate,o", "all")),                 # attention-side products only (17.5 % of the product volume)
            ("c_ffn", arm("fgate,fup,fdown,head", "all")),          # feed-forward products only
            ("c_qkv", arm("q,k,v", "all")),                         # 6.3 % of the volume
            ("c_kv", arm("k,v", "all")),                            # 0.7 %
            ("c_lo_local", arm("all", lay(lambda l: not glob(l)))), # all products split; low K/V planes in sliding layers only
            ("c_lo_global", arm("all", lay(glob))),
            ("c_lo_k", arm("all", "all", "k")),
            ("c_lo_v", arm("all", "all", "v")),
            ("c_sp_local", arm("all@" + lay(lambda l: not glob(l)) + ",head", "all")),   # products of sliding layers only
            ("c_sp_global", arm("all@" + lay(glob) + ",head", "all")),
            ("c_0-39", arm("all@0-39,head", "0-39")),
            ("c_0-31", arm("all@0-31,head", "0-31")),
            ("c_8-39", arm("all@8-39,head", "8-39")),
        ]
    elif kind.startswith("file:"):    # lines "name ENV=.. ENV=.." (# comments); the joined form is NOT added
        for ln in open(kind[5:]):
            ln = ln.split("#")[0].split()
            if ln:
                arms.append((ln[0], " ".join(ln[1:]) or "HOUSHO_MUSE_ATTN=fast"))
    else:
        raise SystemExit("unknown set")

    return arms


total = 0
print(f"""#!/bin/bash
# Precision study, stage 2 (written by scripts/prec/make_arm_slot.py {" ".join(sys.argv[1:])}): arm sets
# {", ".join(p + ":" + k for p, k in SETS)}; one process per arm (tests/muse_diag_dump), final residual dumped.
# Not a timing. Arms that would start after 13 min are skipped (listed). DRY=1: environment only.
set -u
export OMP_NUM_THREADS=8
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
X=/home/shi3z/git/housho-ext/muse-study
P=$X/ref/prec
BIN=$P/bin/muse_diag_dump.{tag}
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,clocks_throttle_reasons.active,memory.used --format=csv,noheader"
[ -x $BIN ] && [ -r $M ] || {{ echo "missing file"; exit 3; }}
T0=$(date +%s)
run() {{ # prompt, ids file, output name, environment...
    local pr=$1 ids=$2 n=$3; shift 3
    if [ -n "${{DRY:-}}" ]; then [ -r $ids ] || echo "MISSING $ids"; echo "dry: $pr/$n env $*"; env "$@" true || echo "BAD ENV"; return; fi
    if [ $(( $(date +%s) - T0 )) -gt 780 ]; then echo "SKIPPED $pr/$n (time)"; return; fi
    mkdir -p $P/runs/$pr/$n || exit 3
    env "$@" nice -n 10 timeout {secs} $BIN $M $ids $P/runs/$pr/$n --dump --layers 51 > $P/runs/$pr/$n.log 2>&1
    echo "EXIT $pr/$n $? $(grep -c 'MUSE_DIAG_DUMP DONE' $P/runs/$pr/$n.log)"
}}
[ -n "${{DRY:-}}" ] || {{ echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN; }}""")
for prompt, kind in SETS:
    ids = "$X/ref/long2675.hf_ids.txt" if prompt == "long2675" else f"$P/prompts/{prompt}.ids.txt"
    for n, e in make(kind):
        print(f"run {prompt} {ids} {n} {e}")
print('[ -n "${DRY:-}" ] || echo "end $(date -Is) gpu $($Q)"')
