#!/usr/bin/env python3
"""文字 N-gram と他の方式の単発検索、完全一致検索、索引の大きさを比べる (LLM は使わない)。

  .venv/bin/python ngram.py --out results/ngram.json                                  # 既存の評価セット
  UCE_BENCH_DATA=~/.museagent/uce-bench2 .venv/bin/python ngram.py --out results/ngram-indep.json

A        現在の検索 (MemoryStore の BM25、語と識別子)
ng2/3/23 語を使わず、空白で区切った並びの文字 2-gram / 3-gram / 両方
h2/3/23  A の語と識別子 + 日中韓の並びの 2-gram / 3-gram / 両方 (一つの BM25)
M3/M23   A と ng3 / ng23 の順位を合成 (RRF)
U        UCE の索引と A の順位を合成
dense    Gemma 埋め込みの余弦
H        A、ng3、dense の順位を合成
"""
import argparse
import json
import os
import random
import re
import resource
import subprocess
import sys
import tempfile
import time

import numpy as np

import common
import retrieval

LEXICAL = {"A": "", "ng2": "2", "ng3": "3", "ng23": "23", "h2": "h2", "h3": "h3", "h23": "h23"}
PATTERNS = {
    "path": r"(?:[\w.-]+/)+[\w-]+\.[A-Za-z]{1,5}\b",
    "identifier": r"\b(?:[a-z]+_[a-z0-9_]{3,}|[a-z]+[A-Z][A-Za-z0-9]{3,})\b",
    "error": r"\b(?:[A-Z][A-Za-z]+(?:Error|Exception)|E[A-Z]{4,}|E\d{3,5})\b",
    "number": r"\b\d{4,}\b|\b\d+\.\d{3,}\b",
}


def load_chunks():
    return [json.loads(x) for x in open(os.path.join(common.DATA, "corpus.jsonl"), encoding="utf-8")]


def build(chunks, mode):
    store = common.MemoryStore(tempfile.mkdtemp(prefix="ng-"), ngram=LEXICAL[mode])
    for c in chunks:
        store.write(c["kind"], c["text"])
    return store


def lexical_rank(stores, method, query, n=20):
    if method in ("M3", "M23"):
        return retrieval.rrf(stores["A"].search(query, 50), stores["ng" + method[1:]].search(query, 50))[:n]
    return stores[method].search(query, n)


def hybrid(stores, dense, query, n=20):
    return retrieval.rrf(stores["A"].search(query, 50), stores["ng3"].search(query, 50), dense)[:n]


def probes(chunks, per_kind=50, seed=3):
    """記録に現れる語で、持っている記録が3件以下のもの。その語だけで引けるかを見る"""
    rng, out = random.Random(seed), []
    for kind, pattern in PATTERNS.items():
        found = sorted({m for c in chunks for m in re.findall(pattern, c["text"])})
        rng.shuffle(found)
        count = 0
        for token in found:
            holders = [i + 1 for i, c in enumerate(chunks) if token in c["text"]]
            if len(holders) <= 3 and len(token) <= 80:
                out.append({"kind": kind, "question": token, "gold": holders})
                count += 1
                if count == per_kind:
                    break
    return out


def cost(mode):
    """別プロセスで索引を作り、増えた常駐メモリと時間を測る"""
    code = f"import ngram,resource,time,json\nc=ngram.load_chunks()\nimport common\n" \
           f"ngram.common.MemoryStore(__import__('tempfile').mkdtemp())\n" \
           f"r0=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss;t=time.monotonic()\ns=ngram.build(c,{mode!r})\n" \
           f"print(json.dumps(dict(build_ms=(time.monotonic()-t)*1000," \
           f"rss_mb=(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss-r0)/1e6,**s.stats())))"
    return json.loads(subprocess.check_output([sys.executable, "-c", code], cwd=common.HERE))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    chunks = load_chunks()
    tasks = json.load(open(os.path.join(common.DATA, "tasks.json"), encoding="utf-8"))
    r = retrieval.Retriever(chunks, "mps")
    stores = {m: build(chunks, m) for m in LEXICAL}
    params = json.load(open(os.path.join(common.HERE, "results", "retrieval.json")))["params"]
    methods = list(LEXICAL) + ["M3", "M23", "U", "dense", "H"]

    def rank(method, q):
        if method == "H":
            return hybrid(stores, r.rank("dense", q, params=params, n=50), q)
        if method in ("U", "dense"):
            return r.rank(method, q, params=params)
        return lexical_rank(stores, method, q)

    report = {"chunks": len(chunks), "chars": sum(len(c["text"]) for c in chunks), "questions": {}, "exact": {},
              "cost": {}}
    for split in ("dev", "test"):
        subset = [t for t in tasks if t["split"] == split]
        if not subset:
            continue
        ranked = {m: [rank(m, t["question"]) for t in subset] for m in methods}
        hit = {m: [bool(set(x[:8]) & set(t["gold"])) for x, t in zip(ranked[m], subset)] for m in methods}
        report["questions"][split] = {
            m: {**retrieval.metrics(ranked[m], subset),
                "vs_A_wins": sum(a and not b for a, b in zip(hit[m], hit["A"])),
                "vs_A_losses": sum(b and not a for a, b in zip(hit[m], hit["A"]))}
            for m in methods}
        report["questions"][split + "_n"] = len(subset)
    exact = probes(chunks)
    for kind in PATTERNS:
        subset = [p for p in exact if p["kind"] == kind]
        report["exact"][kind] = {"n": len(subset), **{
            m: float(np.mean([bool(set(rank(m, p["question"])[:8]) & set(p["gold"])) for p in subset]))
            for m in methods}} if subset else {"n": 0}
    questions = [t["question"] for t in tasks]
    for m in LEXICAL:
        start = time.monotonic()
        for q in questions * 5:
            stores[m].search(q, 8)
        report["cost"][m] = {**cost(m), "search_ms": (time.monotonic() - start) / (len(questions) * 5) * 1000}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    for split, table in report["questions"].items():
        if isinstance(table, dict):
            print("==", split, report["questions"][split + "_n"])
            for m, v in table.items():
                print(f"{m:6} R@1 {v['recall@1']:.2f} R@8 {v['recall@8']:.2f} R@20 {v['recall@20']:.2f} "
                      f"mrr {v['mrr@20']:.2f} empty {v['empty']:.2f}  vsA +{v['vs_A_wins']} -{v['vs_A_losses']}")
    print("== exact hit@8")
    for kind, v in report["exact"].items():
        print(kind, {k: round(x, 2) for k, x in v.items()})
    print("== cost")
    for m, v in report["cost"].items():
        print(f"{m:5}", {k: round(x, 3) for k, x in v.items()})


if __name__ == "__main__":
    main()
