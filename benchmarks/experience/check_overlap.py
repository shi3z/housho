#!/usr/bin/env python3
"""Overlap between the experience-training tasks (Terminal-Bench 2.0) and the evaluation tasks (4.1.0).

Compared per category by 6-word shingles (containment = shared / smaller set): instruction (the specification),
environment (initial files and build recipe), tests, solution. File names of environment are compared too.
Only this report leaves the script; no test or solution text is copied.

usage: check_overlap.py <tb2 tasks dir> <tb41 tasks dir> <out.json>   (run with python3 -I)
"""
import json, os, re, sys

def texts(root, sub):
    out, names = [], set()
    base = os.path.join(root, sub)
    if os.path.isfile(base):
        return open(base, errors="replace").read()[:400000], {os.path.basename(base)}
    for dp, _, fs in os.walk(base):
        for f in sorted(fs):
            p = os.path.join(dp, f)
            try:
                if os.path.getsize(p) > 400000: names.add(f); continue
                b = open(p, "rb").read()
                if b"\0" in b[:4096]: names.add(f); continue
                out.append(b.decode("utf-8", "replace")); names.add(f)
            except OSError: pass
    return "\n".join(out)[:1500000], names

def shingles(s, n=6):
    w = re.findall(r"[A-Za-z0-9_]+", s.lower())
    return set(hash(" ".join(w[i:i + n])) for i in range(max(0, len(w) - n + 1)))

CATS = {"instruction": "instruction.md", "environment": "environment", "tests": "tests", "solution": "solution"}
GENERIC = {"dockerfile", "test.sh", "solve.sh", "test_outputs.py", "docker-compose.yaml", "requirements.txt", "readme.md", "__init__.py", ".gitignore", "main.py", "setup.py", "makefile"}
def load(d):
    r = {}
    for t in sorted(os.listdir(d)):
        p = os.path.join(d, t)
        if not os.path.isdir(p): continue
        e = {}
        for c, sub in CATS.items():
            txt, names = texts(p, sub)
            e[c] = shingles(txt)
            if c == "environment": e["files"] = {n.lower() for n in names} - GENERIC
        r[t] = e
    return r

A, B = load(sys.argv[1]), load(sys.argv[2])
# shingles that many tasks share are boilerplate of the task format (canary lines, test runners): ignore them
from collections import Counter
for c in CATS:
    cnt = Counter()
    for e in list(A.values()) + list(B.values()): cnt.update(e[c])
    common = {h for h, k in cnt.items() if k >= 6}
    for e in list(A.values()) + list(B.values()): e[c] -= common
pairs, worst = [], {}
for a, ea in A.items():
    for b, eb in B.items():
        row = {}
        for c in CATS:
            x, y = ea[c], eb[c]
            row[c] = round(len(x & y) / min(len(x), len(y)), 3) if min(len(x), len(y)) >= 20 else 0.0
        fa, fb = ea["files"], eb["files"]
        row["files"] = round(len(fa & fb) / min(len(fa), len(fb)), 3) if min(len(fa), len(fb)) >= 3 else 0.0
        for c, v in row.items(): worst[c] = max(worst.get(c, 0), v)
        if max(row[c] for c in CATS) >= 0.10 or row["files"] >= 0.5: pairs.append({"training": a, "evaluation": b, **row})
pairs.sort(key=lambda r: -max(r[c] for c in CATS))
out = {"training_tasks": len(A), "evaluation_tasks": len(B), "method": __doc__.strip().split("\n\n")[1].replace("\n", " "),
       "threshold": "listed when any text category >= 0.10 or >= half of the non-generic environment file names are shared",
       "max_containment": worst, "pairs": pairs, "exclude_from_training": sorted({p["training"] for p in pairs})}
json.dump(out, open(sys.argv[3], "w"), indent=1)
print(json.dumps({k: out[k] for k in ("max_containment", "exclude_from_training")}, indent=1)); print(len(pairs), "pairs")
for p in pairs[:15]: print(p)
