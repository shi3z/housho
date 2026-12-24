#!/usr/bin/env python3
"""LLM を使わない探索の比較: 正解の記録が上位 K 件に入るか。

  .venv/bin/python retrieval.py --out results/retrieval.json [--device mps]

A    現在の Housho: MemoryStore の BM25 (src/memory/memory.cpp そのまま)
A-bg 対照: A の日本語を2文字ずつに区切るだけ (UCE を使わない単純な修正)
B    UCE で候補を20件に絞り、BM25 の順で並べる
C    BM25 の候補50件を、UCE の順位と合わせて並べ直す
U    BM25 と UCE の候補を合わせて順位を合成する
uce  UCE の概念インデックスだけ
dense 対照: 同じ Gemma 埋め込みの余弦 (導入はしない。概念化で何が失われるかを見る)
B, C, U は UCE が何も返さないとき A にフォールバックする。
"""
import argparse
import itertools
import json
import os
import tempfile
import time

import numpy as np

import common

PARAMS = {"query_top": 32, "doc_top": 128, "threshold": 0.0, "idf": True}


def rrf(*rankings):
    score = {}
    for ranking in rankings:
        for rank, addr in enumerate(ranking):
            score[addr] = score.get(addr, 0.0) + 1.0 / (60 + rank)
    return sorted(score, key=lambda a: (-score[a], -a))


class Retriever:
    def __init__(self, chunks, device):
        self.chunks = chunks
        base = tempfile.mkdtemp(prefix="uce-")
        t = time.monotonic()
        self.plain = common.MemoryStore(os.path.join(base, "plain"))
        for c in chunks:
            self.plain.write(c["kind"], c["text"])
        self.bm25_build = time.monotonic() - t
        self.bg = common.MemoryStore(os.path.join(base, "bg"), common.bigrams)
        for c in chunks:
            self.bg.write(c["kind"], c["text"])
        t = time.monotonic()
        self.encoder = common.Encoder(device)
        self.load_sec = time.monotonic() - t
        self.index_path = os.path.join(base, "concepts.jsonl")
        self.index = common.ConceptIndex(self.index_path)
        t = time.monotonic()
        concepts, embeddings = self.encoder([c["text"] for c in chunks])
        self.encode_sec = time.monotonic() - t
        self.dense = embeddings
        t = time.monotonic()
        for i, (c, chunk) in enumerate(zip(concepts, chunks)):
            self.index.add(i + 1, c, chunk["source"])
        self.add_sec = time.monotonic() - t
        self.index_bytes = os.path.getsize(self.index_path)

    def encode_query(self, query):
        concepts, embedding = self.encoder([query])
        return concepts[0], embedding[0]

    def rank(self, method, query, encoded=None, params=PARAMS, n=20):
        if method == "A":
            return self.plain.search(query, n)
        if method == "A-bg":
            return self.bg.search(query, n)
        base, suffix = (self.bg, method[:-3]) if method.endswith("-bg") else (self.plain, method)
        concepts, embedding = encoded or self.encode_query(query)
        if suffix == "dense":
            return [int(i) + 1 for i in np.argsort(-(self.dense @ embedding))[:n]]
        uce = [h["id"] for h in self.index.query(concepts, n=50, **params)]
        if suffix == "uce":
            return uce[:n]
        if not uce:
            return base.search(query, n)
        if suffix == "B":
            cands = uce[:20]
            lexical = [a for a in base.search(query, len(self.chunks)) if a in set(cands)]
            return (lexical + [a for a in cands if a not in set(lexical)])[:n]
        lexical = base.search(query, 50)
        if suffix == "C":
            if not lexical:
                return base.search(query, n)
            return [a for a in rrf(lexical, uce) if a in set(lexical)][:n]
        return rrf(lexical, uce)[:n]  # U


def metrics(rankings, tasks):
    out = {}
    for k in (1, 5, 8, 20):
        out[f"recall@{k}"] = np.mean([bool(set(r[:k]) & set(t["gold"])) for r, t in zip(rankings, tasks)])
    out["mrr@20"] = np.mean([next((1 / (i + 1) for i, a in enumerate(r[:20]) if a in t["gold"]), 0)
                             for r, t in zip(rankings, tasks)])
    out["empty"] = np.mean([not r for r in rankings])
    return {k: round(float(v), 3) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="mps")
    args = ap.parse_args()
    chunks = [json.loads(x) for x in open(os.path.join(common.DATA, "corpus.jsonl"), encoding="utf-8")]
    tasks = json.load(open(os.path.join(common.DATA, "tasks.json"), encoding="utf-8"))
    dev = [t for t in tasks if t["split"] == "dev"]
    test = [t for t in tasks if t["split"] == "test"]
    r = Retriever(chunks, args.device)

    times, encoded = [], {}
    for t in tasks:
        start = time.monotonic()
        encoded[t["question"]] = r.encode_query(t["question"])
        times.append(time.monotonic() - start)

    def evaluate(method, subset, params=PARAMS):
        return metrics([r.rank(method, t["question"], encoded[t["question"]], params) for t in subset], subset)

    # 設定は dev だけで選ぶ
    sweep = []
    for qt, dt, th, idf in itertools.product((8, 16, 32, 128), (32, 128), (0.0, 0.5, 0.92278), (True, False)):
        params = {"query_top": qt, "doc_top": dt, "threshold": th, "idf": idf}
        sweep.append({**params, **evaluate("uce", dev, params)})
    best = max(sweep, key=lambda s: (s["recall@8"], s["mrr@20"]))
    params = {k: best[k] for k in PARAMS}

    methods = ["A", "A-bg", "B", "C", "U", "B-bg", "C-bg", "U-bg", "uce", "dense"]
    report = {
        "chunks": len(chunks), "chars": sum(len(c["text"]) for c in chunks), "dev": len(dev), "test": len(test),
        "params": params, "test_metrics": {m: evaluate(m, test, params) for m in methods}, "dev_sweep": sweep,
        "cost": {"device": args.device, "model_load_sec": r.load_sec, "corpus_encode_sec": r.encode_sec,
                 "index_add_sec": r.add_sec, "index_bytes": r.index_bytes, "bm25_build_sec": r.bm25_build,
                 "query_encode_ms_median": float(np.median(times) * 1000)},
    }
    # 探索そのものの時間 (問い合わせの符号化は上で別に測った)
    for m in ("A", "uce", "C"):
        start = time.monotonic()
        for t in test * 5:
            r.rank(m, t["question"], encoded[t["question"]], params)
        report["cost"][f"search_ms_{m}"] = (time.monotonic() - start) / (len(test) * 5) * 1000
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: report[k] for k in ("chunks", "dev", "test", "params", "cost")}, ensure_ascii=False, indent=1))
    for m, v in report["test_metrics"].items():
        print(f"{m:6}", v)


if __name__ == "__main__":
    main()
