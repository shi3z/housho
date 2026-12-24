"""Claude Code の会話ログを、Web UI のタスクと同じ形で読む (読むだけ。Claude Code には何も送らない)。

  会話:     ~/.claude/projects/<作業場所>/<session>.jsonl (1行1記録の追記)
  稼働状況: ~/.claude/sessions/<pid>.json (同じ場所の *.key は読まない)

ログは応答のブロックが出来上がるごとに書かれるので、トークン単位の途中経過や tok/s は分からない。
"""
import collections
import glob
import json
import os
import threading
import time
from datetime import datetime

PREFIX = "cc-"
MAX_EVENTS = 800       # 画面に送る会話の件数 (古い分は省く)
MAX_TEXT = 6000        # ツール結果1件の文字数
FIRST_READ = 8_000_000  # 大きなログは末尾のこのバイト数から読む
LISTED = 30            # 一覧に出す件数 (稼働中のものは別枠で必ず出す)
# claude-mem が裏で動かす観察用の会話は、起動元が記録されないので冒頭の文で見分ける
OBSERVERS = ("You are a Claude-Mem", "Hello memory agent", "PROGRESS SUMMARY CHECKPOINT")


def stamp(text):
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()
    except (AttributeError, ValueError):
        return 0.0


def alive(pid):
    try:
        os.kill(pid, 0)
    except PermissionError:
        return True
    except (OSError, TypeError):
        return False
    return True


class Session:
    """1つのログ。前回の続きからだけ読む"""

    def __init__(self, path, log_factory):
        self.path = path
        self.id = PREFIX + os.path.basename(path)[:-len(".jsonl")]
        self.offset = None
        self.events = collections.deque(maxlen=MAX_EVENTS)
        self.seq = 0             # これまでに追加した events の総数
        self.title = self.first = ""
        self.cwd = self.entrypoint = ""
        self.created = 0.0
        self.log = log_factory()  # 右ペインに流す生成物
        self.usage = {}
        self.tool = ""            # 結果待ちのツール名
        self.waiting_ids = {}
        self.last = 0.0
        self.lock = threading.RLock()

    def add(self, event):
        self.events.append(event)
        self.seq += 1

    def update(self):
        with self.lock:
            try:
                size = os.path.getsize(self.path)
                if self.offset is not None and size == self.offset:
                    return
                with open(self.path, "rb") as f:
                    if self.offset is None or size < self.offset:
                        self.offset = max(0, size - FIRST_READ)
                        if self.offset:
                            self.read_head(f)
                            f.seek(self.offset)
                            self.offset += len(f.readline())
                            self.add({"type": "notice", "text": "古い部分は省略しています"})
                    f.seek(self.offset)
                    for line in f:
                        if not line.endswith(b"\n"):
                            break  # 書きかけ
                        self.offset += len(line)
                        try:
                            self.feed(json.loads(line))
                        except (ValueError, AttributeError, TypeError, KeyError):
                            continue  # 知らない形の行は飛ばす
            except OSError:
                return

    def read_head(self, f):
        """末尾から読む大きなログの題名は、先頭の最初の指示から取る"""
        f.seek(0)
        for _ in range(300):
            try:
                d = json.loads(f.readline(2_000_000))
                content = d["message"]["content"]
                if d["type"] != "user" or d.get("isMeta") or d.get("isSidechain"):
                    continue
                text = content if isinstance(content, str) else next(b["text"] for b in content if b["type"] == "text")
                if text.strip() and not text.lstrip().startswith(("<", "[Request interrupted")):
                    self.first = text.strip().splitlines()[0][:80]
                    return
            except (ValueError, KeyError, TypeError, StopIteration):
                continue

    def feed(self, d):
        kind = d.get("type")
        if kind == "ai-title":
            self.title = str(d.get("aiTitle") or self.title)
            return
        if kind not in ("user", "assistant") or d.get("isSidechain") or d.get("isMeta"):
            return
        self.cwd = d.get("cwd") or self.cwd
        self.entrypoint = d.get("entrypoint") or self.entrypoint
        when = stamp(d.get("timestamp"))
        self.created = self.created or when
        self.last = when or self.last
        message = d.get("message") or {}
        content = message.get("content")
        blocks = [{"type": "text", "text": content}] if isinstance(content, str) else content or []
        if d.get("isCompactSummary"):
            self.add({"type": "notice", "text": "Claude Code がここまでの会話を要約しました"})
            return
        clock = time.strftime("%H:%M:%S", time.localtime(when))
        usage = message.get("usage")
        if kind == "assistant" and usage:
            cached = usage.get("cache_read_input_tokens") or 0
            self.usage = {"cached": cached, "out": usage.get("output_tokens") or 0,
                          "prompt": cached + (usage.get("input_tokens") or 0)
                          + (usage.get("cache_creation_input_tokens") or 0)}
        for b in blocks:
            t = b.get("type")
            if t == "text" and (b.get("text") or "").strip():
                text = b["text"]
                if kind == "user":
                    if text.lstrip().startswith("<"):
                        continue  # system-reminder やコマンドの記録
                    if not text.startswith("[Request interrupted"):
                        self.first = self.first or text.strip().splitlines()[0][:80]
                    self.add({"type": "user", "text": text[:MAX_TEXT]})
                else:
                    self.add({"type": "assistant", "content": text})
                    self.log.write(f"\n── 応答 {clock} ──\n{text}\n")
            elif t == "thinking" and (b.get("thinking") or "").strip():
                self.add({"type": "assistant", "reasoning": b["thinking"]})
                self.log.write(f"\n── 思考 {clock} ──\n{b['thinking']}\n")
            elif t == "tool_use":
                args = b.get("input") if isinstance(b.get("input"), dict) else {}
                self.add({"type": "tool", "id": b.get("id"), "name": b.get("name"), "args": args})
                body = "\n".join(str(v) for k, v in args.items() if k in
                                 ("command", "file_path", "content", "old_string", "new_string", "prompt", "script"))
                self.log.write(f"\n── {b.get('name')} {clock} ──\n{body or json.dumps(args, ensure_ascii=False)}\n")
                self.waiting_ids[b.get("id")] = b.get("name")
            elif t == "tool_result":
                c = b.get("content")
                result = c if isinstance(c, str) else "\n".join(
                    x.get("text", "") for x in c or [] if isinstance(x, dict))
                if b.get("is_error"):
                    result = "エラー: " + result
                self.add({"type": "tool_result", "id": b.get("tool_use_id"), "result": result[:MAX_TEXT]})
                self.log.write(f"\n⇒ {result[:600]}\n")
                self.waiting_ids.pop(b.get("tool_use_id"), None)
        self.tool = next(reversed(self.waiting_ids.values()), "") if self.waiting_ids else ""


class ClaudeTasks:
    def __init__(self, log_factory, root="~/.claude"):
        self.root = os.path.expanduser(root)
        self.log_factory = log_factory
        self.sessions = {}
        self.lock = threading.Lock()
        self._live, self._live_at = {}, 0.0
        self._paths, self._paths_at = {}, 0.0

    def paths(self):
        """session id -> ログのパス。サブエージェントのログは含めない"""
        with self.lock:
            if time.time() - self._paths_at > 3:
                found = glob.glob(os.path.join(self.root, "projects", "*", "*.jsonl"))
                self._paths = {PREFIX + os.path.basename(p)[:-6]: p for p in found}
                self._paths_at = time.time()
            return self._paths

    def live(self):
        """session id -> 稼働中プロセスの情報"""
        with self.lock:
            if time.time() - self._live_at > 1:
                found = {}
                for p in glob.glob(os.path.join(self.root, "sessions", "*.json")):
                    try:
                        with open(p, encoding="utf-8") as f:
                            d = json.load(f)
                        if alive(d.get("pid")):
                            found[PREFIX + d["sessionId"]] = d
                    except (OSError, ValueError, KeyError):
                        continue
                self._live, self._live_at = found, time.time()
            return self._live

    def get(self, task_id):
        path = self.paths().get(task_id)  # 一覧にある名前だけを開く (任意のパスは指定できない)
        if not path:
            return None
        with self.lock:
            session = self.sessions.get(task_id)
            if not session:
                session = self.sessions[task_id] = Session(path, self.log_factory)
        session.update()
        return session

    def status(self, task_id):
        info = self.live().get(task_id)
        if not info:
            return "done"
        return {"idle": "idle", "waiting": "waiting"}.get(info.get("status"), "running")

    def meta(self, session):
        info = self.live().get(session.id) or {}
        named = info.get("name") if info.get("nameSource") not in (None, "derived") else None
        return {"id": session.id, "source": "claude", "status": self.status(session.id),
                "title": named or session.title or session.first or info.get("name") or session.id[3:11],
                "cwd": session.cwd or info.get("cwd", ""), "created": session.created, "effort": "", "mode": ""}

    def listing(self):
        def mtime(task_id):
            try:
                return os.path.getmtime(paths[task_id])
            except OSError:
                return 0.0

        paths, live = self.paths(), self.live()
        ids = list(paths)  # 大半は裏方のログなので、全部を見てから人のタスクだけを数える
        out, stopped = [], 0
        for task_id in sorted(ids, key=mtime, reverse=True):
            session = self.get(task_id)
            if session and self.shown(task_id, session):
                if task_id not in live:
                    stopped += 1
                    if stopped > LISTED:
                        continue
                out.append(self.meta(session))
        return out

    def shown(self, task_id, session):
        """プラグインなどがプログラムから起動したもの (sdk-*) は、人のタスクではないので出さない"""
        entry = session.entrypoint or (self.live().get(task_id) or {}).get("entrypoint") or ""
        return (not entry.startswith("sdk") and not session.first.startswith(OBSERVERS)
                and bool(session.first or session.title))

    def activity(self, since):
        """稼働中 (idle でない) のセッションの状況。since は id -> 受け取り済みの位置"""
        out = []
        for task_id in self.live():
            status = self.status(task_id)
            if status == "idle":
                continue
            session = self.get(task_id)
            if not session or not self.shown(task_id, session):
                continue
            with session.lock:
                log = session.log
                end = log.base + len(log.log)
                start = min(max(since.get(task_id, 0), log.base), end)
                meta = self.meta(session)
                out.append({**session.usage, "id": task_id, "title": meta["title"], "status": status,
                            "source": "claude", "phase": "tool" if session.tool else "between",
                            "tool": session.tool, "elapsed": max(0.0, time.time() - (session.last or time.time())),
                            "chars": 0, "rate": None, "expect": None, "from": start, "text": log.log[start - log.base:]})
        return out

    def follow(self, task_id):
        """SSE 用: 最初に全体、以降は増えた分だけを順に返す (何も無ければ None)"""
        session = self.get(task_id)
        with session.lock:
            seen, status = session.seq, self.status(task_id)
            yield {"type": "snapshot", "task": self.meta(session), "events": list(session.events),
                   "partial": {}, "pending": None}
        quiet = 0
        while True:
            time.sleep(1)
            session.update()
            with session.lock:
                fresh = list(session.events)[max(0, len(session.events) - (session.seq - seen)):] \
                    if session.seq > seen else []
                seen = session.seq
            now = self.status(task_id)
            if now != status:
                status = now
                yield {"type": "status", "status": now}
            yield from fresh
            quiet = 0 if fresh else quiet + 1
            if quiet >= 15:
                quiet = 0
                yield None
