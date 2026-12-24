"""実験用の部品: Housho の記憶検索 (C++)、概念インデックス (Rust)、UCE-Gemma、実際の履歴。"""
import ctypes as C
import glob
import json
import os
import random
import re
import sys
import time

HERE = os.path.dirname(os.path.realpath(__file__))
MODEL_DIR = os.path.expanduser("~/models/uce-gemma")
MODEL_VERSION = "uce-gemma@250b1e7"
# 履歴や質問には利用者の文章が入るので、リポジトリの外に置く
DATA = os.path.expanduser(os.environ.get("UCE_BENCH_DATA", "~/.museagent/uce-bench"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

KINDS = {"user": 0, "assistant": 1, "tool_call": 2, "tool_result": 3}


def cjk(ch):
    return "\u3040" <= ch <= "\u30ff" or "\u3400" <= ch <= "\u9fff" or "\uff66" <= ch <= "\uff9f"


def bigrams(text):
    """対照用: 日本語の並びを2文字ずつに区切るだけ。MemoryStore 自体は変えない"""
    out, run = [], []

    def flush():
        if run:
            out.append(" " + " ".join("".join(run[i:i + 2]) for i in range(max(1, len(run) - 1))) + " ")
            run.clear()

    for ch in text:
        if cjk(ch):
            run.append(ch)
        else:
            flush()
            out.append(ch)
    flush()
    return "".join(out)


class MemoryStore:
    """src/memory/memory.cpp の BM25 検索と、agent.cpp の Engramer"""

    def __init__(self, directory, transform=lambda s: s, ngram=""):
        lib = C.CDLL(os.path.join(HERE, "target", "libhmem.dylib"))
        lib.hm_open.restype, lib.hm_write.restype = C.c_void_p, C.c_uint64
        lib.hm_open.argtypes = [C.c_char_p]
        lib.hm_write.argtypes = [C.c_void_p, C.c_int, C.c_char_p]
        lib.hm_search.argtypes = [C.c_void_p, C.c_char_p, C.c_int, C.c_void_p, C.c_void_p]
        lib.hm_observe.argtypes = [C.c_void_p, C.c_char_p, C.c_uint64]
        lib.hm_predict.argtypes = [C.c_void_p, C.c_char_p, C.c_int, C.c_void_p]
        lib.hm_close.argtypes = [C.c_void_p]
        self.lib, self.transform = lib, transform
        os.environ["HOUSHO_MEMORY_NGRAM"] = ngram  # 開くときに一度だけ読まれる
        self.h = lib.hm_open(directory.encode())
        del os.environ["HOUSHO_MEMORY_NGRAM"]

    def stats(self):
        out = (C.c_uint64 * 2)()
        self.lib.hm_stats.argtypes = [C.c_void_p, C.c_void_p]
        self.lib.hm_stats(self.h, out)
        return {"terms": out[0], "postings": out[1]}

    def write(self, kind, text):
        return self.lib.hm_write(self.h, kind, self.transform(text).encode())

    def search(self, query, k):
        addrs, scores = (C.c_uint64 * k)(), (C.c_float * k)()
        n = self.lib.hm_search(self.h, self.transform(query).encode(), k, addrs, scores)
        return [addrs[i] for i in range(n)]

    def observe(self, query, addr):
        self.lib.hm_observe(self.h, self.transform(query).encode(), addr)

    def predict(self, query, k=4):
        addrs = (C.c_uint64 * k)()
        return [addrs[i] for i in range(self.lib.hm_predict(self.h, self.transform(query).encode(), k, addrs))]


class ConceptIndex:
    def __init__(self, path, model=MODEL_VERSION):
        lib = C.CDLL(os.path.join(HERE, "index", "target", "release", "libuceidx.dylib"))
        lib.uci_open.restype = lib.uci_query.restype = C.c_void_p
        lib.uci_open.argtypes = [C.c_char_p, C.c_char_p]
        lib.uci_add.argtypes = [C.c_void_p, C.c_char_p]
        lib.uci_query.argtypes = [C.c_void_p, C.c_char_p]
        lib.uci_free.argtypes = [C.c_void_p]
        self.lib, self.model = lib, model
        self.h = lib.uci_open(path.encode(), model.encode())
        if not self.h:
            raise RuntimeError("概念インデックスを開けない")

    def add(self, addr, concepts, source):
        entry = {"id": addr, "time": time.time(), "source": source, "model": self.model, "concepts": concepts}
        if self.lib.uci_add(self.h, json.dumps(entry).encode()):
            raise RuntimeError("追加できない")

    def query(self, concepts, n=20, query_top=32, doc_top=128, threshold=0.0, idf=True):
        q = dict(concepts=concepts, n=n, query_top=query_top, doc_top=doc_top, threshold=threshold, idf=idf)
        p = self.lib.uci_query(self.h, json.dumps(q).encode())
        if not p:
            raise RuntimeError("問い合わせが不正")
        try:
            return json.loads(C.string_at(p))
        finally:
            self.lib.uci_free(p)


class Encoder:
    def __init__(self, device="mps"):
        sys.path.insert(0, MODEL_DIR)
        import _model  # 公式実装
        self.model = _model.UCEGemma.from_pretrained(MODEL_DIR, device=device)
        self.device = device

    def __call__(self, texts, batch=16):
        """各文の [(概念ID, 活性値)] (活性の大きい順) と、対照用の埋め込みを返す"""
        embeddings = self.model.embed(texts, batch_size=batch)
        ids, values = self.model.encoder._continuous_scores(embeddings)
        ids, values = ids.cpu().tolist(), values.cpu().tolist()
        return [list(zip(i, v)) for i, v in zip(ids, values)], embeddings

    def label(self, concept_id):
        return self.model.labels[concept_id]


def claude_chunks(windows=8, per_session=100, seed=11, size=1500, exclude=("ad1c0bdb",)):
    """独立した履歴: 人が Claude Code を動かした会話ログ。この実験をした会話は除く。内容は手元の LLM にしか渡さない"""
    def human(path):
        """記憶プラグインの観察用やプログラムからの起動 (ログの大半) は、作業履歴に数えない"""
        with open(path, encoding="utf-8", errors="replace") as f:
            head = f.read(400_000)
        return not any(m in head for m in ('"entrypoint":"sdk', "You are a Claude-Mem", "Hello memory agent",
                                           "PROGRESS SUMMARY CHECKPOINT"))

    def one(path):
        out = []
        with open(path, encoding="utf-8", errors="replace") as f:
            for n, line in enumerate(f):
                try:
                    d = json.loads(line)
                except ValueError:
                    continue
                if d.get("type") not in ("user", "assistant") or d.get("isSidechain") or d.get("isMeta"):
                    continue
                content = (d.get("message") or {}).get("content")
                blocks = [{"type": "text", "text": content}] if isinstance(content, str) else content or []
                for b in blocks:
                    kind, text = d["type"], ""
                    if b.get("type") == "text":
                        text = re.sub(r"<system-reminder>.*?</system-reminder>", "", b.get("text") or "", flags=re.S)
                    elif b.get("type") == "tool_use":
                        kind, text = "tool_call", f"{b.get('name')} {json.dumps(b.get('input'), ensure_ascii=False)}"
                    elif b.get("type") == "tool_result":
                        c = b.get("content")
                        kind = "tool_result"
                        text = c if isinstance(c, str) else "\n".join(x.get("text", "") for x in c or [] if isinstance(x, dict))
                    for at in range(0, len(text), size):
                        piece = text[at:at + size]
                        if piece.strip():
                            out.append({"kind": KINDS[kind], "text": piece,
                                        "source": f"{os.path.basename(path)}#{n}+{at}"})
        return out

    paths = sorted(p for p in glob.glob(os.path.expanduser("~/.claude/projects/*/*.jsonl"))
                   if not os.path.basename(p).startswith(exclude) and human(p))
    # 人のセッションは少ないので、全部の記録を per_session 件ごとの区間に切り、区間を無作為に選ぶ
    blocks = []
    for path in paths:
        part = one(path)
        blocks += [part[i:i + per_session] for i in range(0, len(part), per_session)]
    random.Random(seed).shuffle(blocks)
    return [c for block in blocks[:windows] for c in block]


def history_chunks(size=1500):
    """Web UI の実際の履歴を、記憶の1件ずつに分ける"""
    chunks = []
    for path in sorted(glob.glob(os.path.expanduser("~/.museagent/web/*.json"))):
        with open(path, encoding="utf-8") as f:
            history = json.load(f).get("history", [])
        for i, m in enumerate(history):
            parts = []
            if m.get("content"):
                parts.append((m["role"] if m["role"] != "tool" else "tool_result", m["content"]))
            for tc in m.get("tool_calls") or []:
                parts.append(("tool_call", f"{tc['function']['name']} {tc['function']['arguments']}"))
            for kind, text in parts:
                for at in range(0, len(text), size):
                    piece = text[at:at + size]
                    if piece.strip():
                        chunks.append({"kind": KINDS.get(kind, 1), "text": piece,
                                       "source": f"{os.path.basename(path)}#{i}+{at}"})
    return chunks
