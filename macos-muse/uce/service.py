#!/usr/bin/env python3
"""概念の可視化用サービス。webui.py --uce が起動して中継する (127.0.0.1 のみ)。

エージェントとは別のプロセスで、LLM のリクエストには関与しない。起動時に実際の履歴を索引化する。
表示する値はすべてその場の計算か、agentbench.py が記録した実行結果。
"""
import argparse
import json
import os
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import common

KIND_NAMES = {v: k for k, v in common.KINDS.items()}


class State:
    def __init__(self, device):
        corpus = os.path.join(common.DATA, "corpus.jsonl")
        if os.path.exists(corpus):  # ベンチマークと同じ記録 (番地が一致する)
            self.chunks = [json.loads(x) for x in open(corpus, encoding="utf-8")]
        else:
            self.chunks = common.history_chunks()
        self.encoder = common.Encoder(device)
        self.index = common.ConceptIndex(os.path.join(tempfile.mkdtemp(prefix="uce-ui-"), "c.jsonl"))
        self.docs = []
        t = time.monotonic()
        concepts, _ = self.encoder([c["text"] for c in self.chunks]) if self.chunks else ([], None)
        self.build_sec = time.monotonic() - t
        for i, (c, chunk) in enumerate(zip(concepts, self.chunks)):
            self.index.add(i + 1, c, chunk["source"])
            self.docs.append(dict(c))
        self.lock = threading.Lock()  # GPU への投入は1本ずつ

    def concept(self, concept_id, activation):
        meta = self.encoder.model.concept_dict[concept_id]
        return {"id": concept_id, "label": meta["label"], "category": meta.get("category"),
                "activation": round(activation, 4), "active": activation > self.encoder.model.config["binary_threshold"]}

    def encode(self, text):
        t = time.monotonic()
        with self.lock:
            concepts = self.encoder([text])[0][0]
        return concepts, (time.monotonic() - t) * 1000

    def view(self, text):
        concepts, ms = self.encode(text)
        return {"concepts": [{**self.concept(c, a), "rank": i + 1} for i, (c, a) in enumerate(concepts[:40])],
                "encode_ms": round(ms, 1)}

    def context(self, addr):
        c = self.chunks[addr - 1]
        return {"id": addr, "kind": KIND_NAMES.get(c["kind"]), "source": c["source"], "text": c["text"]}

    def graph(self, text, trace=None):
        concepts, ms = self.encode(text)
        t = time.monotonic()
        hits = self.index.query(concepts, n=12, query_top=32)
        search_ms = (time.monotonic() - t) * 1000
        searched = set(trace["searched"]) if trace else set()
        opened = set(trace["opened"]) if trace else set()
        adopted = trace["adopted"] if trace else 0
        scores = {h["id"]: h["score"] for h in hits}
        # 索引の上位に加えて、実行で開いた記録と採用した記録は必ず出す
        ids = list(scores) + [a for a in sorted(opened | {adopted}) if a and a not in scores]
        query = dict(concepts[:32])
        shown = {}
        contexts = []
        for addr in ids:
            doc = self.docs[addr - 1]
            shared = sorted((c for c in query if c in doc), key=lambda c: -query[c] * doc[c])[:6]
            for c in shared:
                shown[c] = max(shown.get(c, 0), query[c])
            chunk = self.chunks[addr - 1]
            contexts.append({"id": addr, "kind": KIND_NAMES.get(chunk["kind"]), "preview": chunk["text"][:80],
                             "score": round(scores.get(addr, 0.0), 3), "indexed": addr in scores,
                             "searched": addr in searched, "opened": addr in opened, "adopted": addr == adopted,
                             "edges": [{"concept": c, "activation": round(doc[c], 4)} for c in shared]})
        top = sorted(shown, key=lambda c: -shown[c])[:14]
        for c in contexts:
            c["edges"] = [e for e in c["edges"] if e["concept"] in top]
        return {"text": text, "concepts": [self.concept(c, query[c]) for c in top], "contexts": contexts,
                "encode_ms": round(ms, 1), "search_ms": round(search_ms, 2), "corpus": len(self.chunks)}

    def traces(self):
        """agentbench.py が記録した実行。質問の本文は利用者のデータ置き場から読む"""
        try:
            with open(os.path.join(common.HERE, "results", "agent.json"), encoding="utf-8") as f:
                rows = json.load(f)["rows"]
            with open(os.path.join(common.DATA, "tasks.json"), encoding="utf-8") as f:
                tasks = [t for t in json.load(f) if t["split"] == "test"]
        except OSError:
            return []
        return [{"mode": r["mode"], "task": r["task"], "question": tasks[r["task"]]["question"],
                 "searched": sorted(set(r["candidates"])), "opened": r["reads"], "adopted": r.get("adopted", 0),
                 "success": r["success"], "llm_calls": r["llm_calls"], "latency": round(r["latency"], 2)}
                for r in rows]


def serve(state, port):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def reply(self, status, data):
            body = json.dumps(data, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def handle_any(self, data):
            path, _, arg = self.path.partition("?")
            try:
                if path == "/encode":
                    return self.reply(200, state.view(str(data["text"])[:20000]))
                if path == "/graph":
                    trace = state.traces()[data["trace"]] if "trace" in data else None
                    return self.reply(200, state.graph(trace["question"] if trace else str(data["text"])[:20000], trace))
                if path == "/context":
                    addr = int(arg.removeprefix("id="))
                    if not 1 <= addr <= len(state.chunks):
                        raise ValueError("番地が範囲外")
                    return self.reply(200, state.context(addr))
                if path == "/traces":
                    return self.reply(200, {"traces": state.traces()})
                return self.reply(404, {"error": "not found"})
            except (ValueError, KeyError, IndexError, TypeError) as e:
                return self.reply(400, {"error": str(e)})

        def do_GET(self):
            self.handle_any({})

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            if length > 200_000:
                return self.reply(413, {"error": "大きすぎる"})
            try:
                data = json.loads(self.rfile.read(length) or b"{}")
            except ValueError:
                return self.reply(400, {"error": "JSON が不正"})
            self.handle_any(data)

    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7870)
    ap.add_argument("--device", default="mps")
    args = ap.parse_args()
    state = State(args.device)
    print(f"uce: {len(state.chunks)} 件を {state.build_sec:.1f}s で索引化", flush=True)
    # 親の webui が落ちたら一緒に終わる
    parent = os.getppid()

    def watch():
        while os.getppid() == parent:
            time.sleep(2)
        os._exit(0)

    threading.Thread(target=watch, daemon=True).start()
    serve(state, args.port)


if __name__ == "__main__":
    main()
