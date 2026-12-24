"""MemorySearch / MemoryWrite。

検索は Housho の記憶検索 (src/memory/memory.cpp の BM25。uce/native/build.sh で作る共有ライブラリ) を使い、
空白の無い日本語のために文字 trigram 索引の順位を合成する。新しい RAG 基盤は使わない。
対象: 保存した記憶、Web UI のタスクの会話、Claude Code のログ (~/.claude/projects)。すべて手元で読む。
"""
import ctypes as C
import glob
import json
import os
import re
import shutil
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
LIB = os.path.join(HERE, "uce", "target", "libhmem.dylib")
STORE = os.path.expanduser("~/.housho/memory/records.jsonl")
TASKS = os.path.expanduser("~/.museagent/web_tasks")
CLAUDE = os.path.expanduser("~/.claude/projects")
CONFIDENCE = ("stated", "observed", "inferred")  # 利用者が述べた / 実行して確かめた / 推測
MAX_FILES, MAX_CHUNKS, CHUNK = 150, 20000, 1500
_lock = threading.Lock()
_cache = {}  # ファイル → (mtime, size, chunks)
_index = None  # (署名, ライブラリ, ハンドル2つ, chunks, 作業ディレクトリ)


# ---------------------------------------------------------------- 書き込み

def _records():
    try:
        with open(STORE, encoding="utf-8") as f:
            return [json.loads(x) for x in f if x.strip()]
    except FileNotFoundError:
        return []


def memory_write(tools, text, source="", confidence="observed"):
    text = str(text).strip()
    if not text:
        return "引数エラー: text が空"
    if confidence not in CONFIDENCE:
        return f"引数エラー: confidence は {' / '.join(CONFIDENCE)}"
    with _lock:
        records = _records()
        now = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        found = next((r for r in records if r["text"] == text), None)
        if found:
            found.update(updated=now, confidence=confidence, source=source or found["source"])
        else:
            found = {"id": max([r["id"] for r in records], default=0) + 1, "text": text,
                     "source": source or "agent", "updated": now, "confidence": confidence}
            records.append(found)
        os.makedirs(os.path.dirname(STORE), mode=0o700, exist_ok=True)
        with open(STORE + ".tmp", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
        os.chmod(STORE + ".tmp", 0o600)
        os.replace(STORE + ".tmp", STORE)
    return f"記憶 {found['id']} を保存した"


# ---------------------------------------------------------------- 読み込み

def _split(text):
    return [text[i:i + CHUNK] for i in range(0, len(text), CHUNK - 100)]


def _text_of(content):
    if isinstance(content, str):
        return content
    return "\n".join(b.get("text", "") for b in content or [] if isinstance(b, dict) and b.get("type") == "text")


def _messages(path):
    """(役割, 本文, 時刻)"""
    if path.endswith(".jsonl"):  # Claude Code
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                try:
                    d = json.loads(line)
                    if d.get("type") in ("user", "assistant") and not d.get("isMeta") and not d.get("isSidechain"):
                        yield d["type"], _text_of(d["message"]["content"]), str(d.get("timestamp", ""))[:19]
                except (ValueError, KeyError, TypeError, AttributeError):
                    continue
    else:  # Web UI のタスク
        with open(path, encoding="utf-8") as f:
            task = json.load(f)
        when = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(task.get("created", 0)))
        for m in task.get("history", []):
            if m.get("role") in ("user", "assistant"):
                yield m["role"], _text_of(m.get("content")), when
            for call in m.get("tool_calls") or []:
                yield "tool_call", call["function"]["name"] + " " + call["function"]["arguments"][:600], when


def _file_chunks(path):
    st = os.stat(path)
    hit = _cache.get(path)
    if hit and hit[:2] == (st.st_mtime, st.st_size):
        return hit[2]
    label = ("claude:" if path.endswith(".jsonl") else "task:") + os.path.basename(path).rsplit(".", 1)[0][:12]
    chunks = []
    try:
        for n, (role, text, when) in enumerate(_messages(path)):
            if len(text.strip()) >= 8:
                chunks += [{"source": f"{label}#{n}", "role": role, "updated": when, "text": part}
                           for part in _split(text)]
    except (OSError, ValueError, KeyError, TypeError):
        pass
    _cache[path] = (st.st_mtime, st.st_size, chunks)
    return chunks


def _collect():
    chunks = [{"source": f"memory:{r['id']} ({r['source']})", "role": r["confidence"], "updated": r["updated"][:19],
               "text": r["text"]} for r in _records()]
    paths = []
    for pattern in (os.path.join(TASKS, "*.json"), os.path.join(CLAUDE, "*", "*.jsonl")):
        paths += glob.glob(pattern)
    paths.sort(key=os.path.getmtime, reverse=True)
    for path in paths[:MAX_FILES]:
        chunks += _file_chunks(path)
        if len(chunks) >= MAX_CHUNKS:
            break
    return chunks[:MAX_CHUNKS]


# ---------------------------------------------------------------- 検索

def _library():
    lib = C.CDLL(LIB)
    lib.hm_open.restype, lib.hm_write.restype = C.c_void_p, C.c_uint64
    lib.hm_open.argtypes = [C.c_char_p]
    lib.hm_write.argtypes = [C.c_void_p, C.c_int, C.c_char_p]
    lib.hm_search.argtypes = [C.c_void_p, C.c_char_p, C.c_int, C.c_void_p, C.c_void_p]
    lib.hm_close.argtypes = [C.c_void_p]
    return lib


def _build(chunks, signature):
    global _index
    if _index and _index[0] == signature:
        return _index
    if _index:
        for handle in _index[2]:
            _index[1].hm_close(handle)
        shutil.rmtree(_index[4], ignore_errors=True)
    lib, work, handles = _library(), tempfile.mkdtemp(prefix="hmem-"), []
    before = os.environ.get("HOUSHO_MEMORY_NGRAM")
    for i, ngram in enumerate(("", "3")):
        os.environ["HOUSHO_MEMORY_NGRAM"] = ngram  # 開くときに一度だけ読まれる
        handle = lib.hm_open(os.path.join(work, str(i)).encode())
        for c in chunks:
            lib.hm_write(handle, 0, c["text"].encode("utf-8", "replace"))
        handles.append(handle)
    os.environ.pop("HOUSHO_MEMORY_NGRAM")
    if before is not None:
        os.environ["HOUSHO_MEMORY_NGRAM"] = before
    _index = (signature, lib, handles, chunks, work)
    return _index


def _ranked(query, limit):
    chunks = _collect()
    signature = (len(chunks), hash(tuple((c["source"], c["updated"], len(c["text"])) for c in chunks)))
    _, lib, handles, chunks, _ = _build(chunks, signature)
    scores = {}
    for handle in handles:  # 順位の逆数を足して合成する
        addrs, raw = (C.c_uint64 * 50)(), (C.c_float * 50)()
        for rank in range(lib.hm_search(handle, query.encode(), 50, addrs, raw)):
            i = addrs[rank] - 1
            scores[i] = scores.get(i, 0) + 1 / (60 + rank)
    return [chunks[i] for i in sorted(scores, key=scores.get, reverse=True)[:limit]]


def memory_search(tools, query, limit=6):
    if not os.path.exists(LIB):
        return "エラー: 記憶検索のライブラリが無い。macos-muse/uce/native/build.sh を実行する"
    with _lock:
        hits = _ranked(str(query), max(1, min(int(limit), 20)))
    words = [w for w in re.split(r"\s+", str(query).lower()) if w]
    out = []
    for c in hits:
        low = c["text"].lower()
        at = next((low.find(w) for w in words if w in low), 0)
        snippet = c["text"][max(0, at - 100):at + 500].replace("\n", " ")
        out.append(f"[{c['source']}] {c['role']} {c['updated']}\n  {snippet}")
    return "\n".join(out) or "該当なし"
