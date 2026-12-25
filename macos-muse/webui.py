#!/usr/bin/env python3
"""agent.py の Web UI。エージェントの挙動はすべて agent.py にあり、ここは配信と画面への中継だけ。

  ./webui.py                       # localhost と Tailscale のアドレスで待ち受ける
  ./webui.py --port 8090
  ./webui.py --host 127.0.0.1      # 待ち受けアドレスを指定 (複数回指定可)

認証は無い。このUIに届く相手はこのマシンでコマンドを実行できるので、信頼できる網にだけ公開すること。
"""

import argparse
import collections
import fcntl
import hmac
import io
import secrets
import shutil
import json
import os
import queue
import re
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

import agent
import schedule
import browser
import toolkit
import claude_tasks

STATIC_DIR = os.path.join(agent.HERE, "web")
TASK_DIR = os.path.join(agent.STATE_DIR, "web")
PROMPT_FILE = os.path.join(agent.STATE_DIR, "system_prompt.txt")
STATIC = {"/": ("index.html", "text/html"),
          "/app.js": ("app.js", "text/javascript"),
          "/style.css": ("style.css", "text/css")}
EFFORTS = ("low", "medium", "high", "xhigh")
MAX_PARALLEL = 4  # muse-inference serve の既定の同時セッション数


def load_system_prompt():
    try:
        with open(PROMPT_FILE, encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return ""


def save_system_prompt(text):
    with open(PROMPT_FILE + ".tmp", "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(PROMPT_FILE + ".tmp", PROMPT_FILE)


def ui_version():
    """画面のファイルが変わったら、開いたままのタブに読み直させる"""
    return max(os.path.getmtime(os.path.join(STATIC_DIR, name)) for name, _ in STATIC.values())


class WebPermissions(agent.Permissions):
    """端末の y/N の代わりに、画面の承認ボタンを待つ"""

    def __init__(self, task):
        super().__init__(task.mode, task.cwd)
        self.task = task

    def _ask(self, question, allow_always=False):
        answer = self.task.ask(question, allow_always)
        if allow_always and answer == "always":
            self.always_bash = True
        return answer in ("yes", "always")


class WebAgent(agent.Agent):
    show = False

    def __init__(self, task, server):
        self.task = task
        super().__init__(server, WebPermissions(task), task.effort, task.cwd)
        self.log_path = os.path.join(TASK_DIR, f"{task.id}.log.jsonl")
        self.history = task.history
        extra = load_system_prompt().strip()
        if extra:  # ターンごとに読むので、保存すれば次の指示から効く
            self.system["content"] += "\n\nユーザーが設定した指示 (必ず守ること):\n" + extra
        self.tools.cancel = server.cancel

    def say(self, *args):
        pass

    def emit(self, kind, **data):
        self.task.emit(kind, **data)

    def take_notes(self):
        with self.task.lock:
            notes, self.task.notes = self.task.notes, []
        return notes

    def unattended(self):
        return True  # ラウンド上限を有効にする


class Activity:
    """右ペインに出す動作状況。保存はしない。log は生成されたトークンを順に足していく"""

    LIMIT = 200_000
    # 直近の prefill 速度 (tok/s)。全タスク共通。エンジンは途中経過を返さないので、進捗はここから推定する
    rates = collections.deque([1200.0], maxlen=8)

    def __init__(self):
        self.phase = "idle"
        self.since = time.time()
        self.log = ""
        self.base = 0  # 古い分を捨てた文字数 (log[0] の通し位置)
        self.stats = {}
        self.started = self.first = None
        self.chars = 0
        self.raw = False

    def write(self, text):
        self.log += text
        if len(self.log) > self.LIMIT:
            cut = len(self.log) - self.LIMIT // 2
            self.log, self.base = self.log[cut:], self.base + cut

    def enter(self, phase):
        self.phase, self.since = phase, time.time()

    def update(self, kind, data):
        now = time.time()
        if kind in ("request", "compacting"):
            self.enter("compact" if kind == "compacting" else "prefill")
            self.started, self.first, self.chars, self.raw = now, None, 0, False
            self.stats.pop("prefill_sec", None)
            self.stats.pop("prefill_tps", None)
            if kind == "compacting":
                self.stats["images"] = []  # 要約の呼び出しには画像を入れない
            self.stats.update(data)
            self.write(f"\n── {'履歴の要約' if kind == 'compacting' else '生成'} {time.strftime('%H:%M:%S')} ──\n")
        elif kind == "delta":
            if self.first is None:
                self.first = now
                self.stats["prefill_sec"] = now - (self.started or now)
                if self.phase == "prefill":
                    self.enter("decode")
            # 生トークンが届くリクエストでは、解析後の差分は重複なので足さない
            self.raw = self.raw or data["key"] == "raw"
            if self.raw == (data["key"] == "raw"):
                self.chars += len(data["text"])
                self.write(data["text"])
        elif kind == "usage":
            decode = data["sec"] - (data["ttft"] or 0)
            new, sec = data["prompt"] - data["cached"], self.stats.get("prefill_sec", 0)
            if new > 0 and sec > 0:
                self.stats["prefill_tps"] = new / sec
                if new >= 1000:  # 小さいリクエストは固定の待ち時間が大半で、速度の目安にならない
                    self.rates.append(new / sec)
            self.stats.update(data, new=new, tps=data["out"] / decode if data["ttft"] and decode > 0.5 else None)
        elif kind == "tool":
            self.enter("tool")
            self.stats["tool"] = data["name"]
        elif kind == "tool_result":
            self.write(f"\n⇒ {data['result'][:600]}\n")
            self.enter("between")

    def view(self, since):
        now = time.time()
        live = self.phase in ("decode", "compact") and self.first
        end = self.base + len(self.log)
        start = min(max(since, self.base), end)
        expect = None
        if self.phase in ("prefill", "compact") and not self.first and self.stats.get("new"):
            expect = self.stats["new"] / statistics.median(self.rates)
        return {**self.stats, "expect": expect, "phase": self.phase, "elapsed": now - self.since,
                "chars": self.chars, "rate": self.chars / (now - self.first) if live and now - self.first > 0.5 else None,
                "from": start, "text": self.log[start - self.base:]}


class Task:
    """1つの会話。events は画面の再描画用、history はモデルに送る会話"""

    def __init__(self, data):
        self.id = data["id"]
        self.title = data["title"]
        self.cwd = data["cwd"]
        self.effort = data["effort"]
        self.mode = data["mode"]
        self.created = data["created"]
        self.status = data.get("status", "idle")
        self.events = data.get("events", [])
        self.history = data.get("history", [])
        self.partial = {"reasoning_content": [], "content": []}
        self.activity = Activity()
        self.pending = None  # 承認待ち {"id", "question", "allow_always"}
        self.notes = []
        self.lock = threading.RLock()
        self.subscribers = set()
        self.agent = None
        self.cancel = threading.Event()
        self.answer = None
        self.answered = threading.Event()
        self.deleted = False

    def meta(self):
        return {"id": self.id, "title": self.title, "cwd": self.cwd, "effort": self.effort,
                "mode": self.mode, "created": self.created, "status": self.status}

    def save(self):
        with self.lock:
            if self.deleted:
                return
            data = {**self.meta(), "events": self.events, "history": self.history}
            path = os.path.join(TASK_DIR, f"{self.id}.json")
            with open(path + ".tmp", "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False)
            os.replace(path + ".tmp", path)

    # ---- 配信

    def publish(self, message):
        with self.lock:
            for q in self.subscribers:
                q.put(message)

    def emit(self, kind, **data):
        with self.lock:
            self.activity.update(kind, data)
            if kind in ("request", "compacting") or data.get("key") == "raw":
                return  # 右ペイン専用
            event = {"type": kind, **data}
            if kind != "delta":
                event["at"] = time.time()  # 発行・完了の日時を記録して表示する
            if kind == "delta":
                self.partial[data["key"]].append(data["text"])
            else:
                if kind == "assistant":
                    for parts in self.partial.values():
                        parts.clear()
                self.events.append(event)
            self.publish(event)
        if kind in ("assistant", "tool_result"):
            self.save()

    def set_status(self, status):
        with self.lock:
            self.status = status
            self.publish({"type": "status", "status": status})
        self.save()

    def subscribe(self):
        """現時点の全体像と、以降の差分を受けるキューを同じロック内で取り出す"""
        q = queue.Queue()
        with self.lock:
            snapshot = {"type": "snapshot", "task": self.meta(), "events": list(self.events),
                        "partial": {k: "".join(v) for k, v in self.partial.items()},
                        "pending": self.pending}
            self.subscribers.add(q)
        return snapshot, q

    # ---- 承認

    def ask(self, question, allow_always):
        with self.lock:
            if self.cancel.is_set():
                raise agent.Cancelled()
            self.answered.clear()
            self.answer = None
            self.pending = {"id": uuid.uuid4().hex, "question": question, "allow_always": allow_always}
            self.publish({"type": "approval", "pending": self.pending})
        self.set_status("waiting")
        self.answered.wait()
        with self.lock:
            self.pending = None
            self.publish({"type": "approval", "pending": None})
        if self.cancel.is_set():
            raise agent.Cancelled()
        self.set_status("running")
        return self.answer

    def reply(self, ask_id, answer):
        with self.lock:
            if not self.pending or self.pending["id"] != ask_id:
                return False
            self.answer = answer
            self.answered.set()
            return True

    def stop(self):
        with self.lock:
            self.cancel.set()
            self.answered.set()
            if self.agent:
                self.agent.server.abort()


class SearchTraces:
    """--traces: uce/bench2.py の実行ログを見せるための読み出し (UCE もモデルも使わない)"""
    CORPORA = {"web": "~/.museagent/uce-bench", "indep": "~/.museagent/uce-bench2"}

    def __init__(self, path):
        self.path = os.path.expanduser(path)
        self.corpora = {}

    def rows(self):
        out = []
        with open(self.path, encoding="utf-8") as f:
            for line in f:
                try:
                    out.append(json.loads(line))
                except ValueError:
                    pass  # 実行中の書きかけの行
        return out

    def record(self, name, addr):
        if name not in self.corpora:
            path = os.path.join(os.path.expanduser(self.CORPORA[name]), "corpus.jsonl")
            with open(path, encoding="utf-8") as f:
                self.corpora[name] = [json.loads(x) for x in f]
        return self.corpora[name][addr - 1]["text"]

    def listing(self):
        keys = ("set", "task", "mode", "seed", "success", "found", "question")
        return {"runs": [{"id": i, **{k: r[k] for k in keys}} for i, r in enumerate(self.rows())]}

    def detail(self, run):
        rows = self.rows()
        if not 0 <= run < len(rows):
            raise ValueError("実行の番号が範囲外")
        r = rows[run]
        seen = {a for s in r["steps"] for a in s.get("hits", []) + [s.get("addr", 0), s.get("source", 0)] if a}
        records = {a: self.record(r["set"], a)[:2000] for a in seen
                   if a <= len(self.corpora.get(r["set"]) or [None] * a)}
        keys = ("set", "task", "mode", "seed", "success", "graded_by", "question", "expected", "answer", "gold",
                "adopted", "steps", "llm_calls", "latency", "prefill", "decode")
        return {**{k: r[k] for k in keys}, "records": records}


class SystemSampler:
    """CPU・メモリ・SSD の使用率を 1 秒ごとに測り、直近 2 分を残す (状況ペインのグラフ用)"""

    def __init__(self):
        self.lock = threading.Lock()
        self.history = collections.deque(maxlen=120)
        self.last = 0.0
        self.latest = None
        self._prev_cpu_time = None  # 前回の全プロセスの CPU 時間合計 (秒)
        self._prev_wall = None

    def _measure(self):
        # %cpu はプロセス開始からの平均でほぼ動かないので、CPU 時間の増加量から瞬時値にする
        cpu = 0.0
        try:
            out = subprocess.run(["ps", "-A", "-o", "time="], capture_output=True, text=True, timeout=5).stdout
            cpu_time = 0.0
            for token in out.split():
                parts = token.split(":")
                seconds = 0.0
                for part in parts[:-1]:
                    seconds = seconds * 60 + float(part)
                cpu_time += seconds + float(parts[-1])
            wall = time.time()
            if self._prev_cpu_time is not None and wall > self._prev_wall:
                cpu = min(100.0, (cpu_time - self._prev_cpu_time) / (wall - self._prev_wall)
                          / max(os.cpu_count() or 1, 1) * 100.0)
            self._prev_cpu_time, self._prev_wall = cpu_time, wall
        except (OSError, subprocess.SubprocessError, ValueError, IndexError):
            pass

        mem_pct, mem_used, mem_total = 0.0, 0.0, 0.0
        try:
            out = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=5).stdout
            page_size = 16384
            pages = {}
            for line in out.splitlines():
                if "page size of" in line:
                    page_size = int(re.search(r"of (\d+) bytes", line).group(1))
                m = re.match(r"Pages (\w+):\s+(\d+)\.", line)
                if m:
                    pages[m.group(1)] = int(m.group(2))
            mem_total = os.sysconf("SC_PHYS_PAGES") * page_size
            used_pages = pages.get("active", 0) + pages.get("wired", 0) + pages.get("occupied", 0)
            mem_used = used_pages * page_size
            mem_pct = 100.0 * mem_used / mem_total if mem_total else 0.0
        except (OSError, subprocess.SubprocessError, ValueError, AttributeError):
            pass

        disk_pct, disk_free, disk_total = 0.0, 0.0, 0.0
        try:
            usage = shutil.disk_usage("/")
            disk_total, disk_free = usage.total, usage.free
            disk_pct = 100.0 * usage.used / usage.total if usage.total else 0.0
        except OSError:
            pass

        return {"t": round(time.time(), 1), "cpu": round(cpu, 1), "mem": round(mem_pct, 1), "disk": round(disk_pct, 1),
                "mem_used_gb": round(mem_used / 2**30, 1), "mem_total_gb": round(mem_total / 2**30, 1),
                "disk_free_gb": round(disk_free / 2**30, 1), "disk_total_gb": round(disk_total / 2**30, 1)}

    def snapshot(self):
        with self.lock:
            if self.latest is not None and time.time() - self.last < 1.0:
                return {"latest": self.latest, "history": list(self.history)}
            sample = self._measure()
            self.history.append(sample)
            self.latest = sample
            self.last = time.time()
            return {"latest": sample, "history": list(self.history)}


class App:
    uce = None  # --uce のときの概念サービスの URL
    traces = None  # --traces のときの SearchTraces
    claude = None  # Claude Code のログの読み出し (--no-claude で無効)

    def __init__(self, inference):
        self.inference = inference
        self.system = SystemSampler()
        self.tasks = {}
        self.lock = threading.Lock()
        self.slots = threading.Semaphore(MAX_PARALLEL)
        os.makedirs(TASK_DIR, exist_ok=True)
        # 別の Web UI が同じ置き場を使っている間は、その実行中タスクを「中断」に書き換えない
        self.owner = open(os.path.join(TASK_DIR, ".lock"), "w")
        try:
            fcntl.flock(self.owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
            sole = True
        except OSError:
            sole = False
        self.sole = sole
        for name in os.listdir(TASK_DIR):
            if not name.endswith(".json"):
                continue
            try:
                with open(os.path.join(TASK_DIR, name), encoding="utf-8") as f:
                    task = Task(json.load(f))
            except (OSError, ValueError, KeyError) as e:
                print(f"読み込めないタスクを無視: {name}: {e}")
                continue
            if sole and task.status in ("queued", "running", "waiting"):
                repair_history(task.history)
                task.events.append({"type": "notice", "text": "サーバー再起動により中断されました"})
                task.status = "stopped"
                task.save()
            self.tasks[task.id] = task

    def run_scheduled(self, job):
        """予定の実行は画面に出るタスクにする。(状態, 報告) を返す"""
        task = self.create(job["prompt"], job["cwd"], "low", "auto")
        deadline = time.monotonic() + 3600
        while task.status in ("queued", "running", "waiting") and time.monotonic() < deadline:
            time.sleep(1)
        if task.status in ("queued", "running", "waiting"):
            task.stop()
        report = next((e.get("report", "") for e in reversed(task.events) if e.get("type") == "finish"), "")
        return task.status, report

    def create(self, prompt, cwd, effort, mode):
        if effort not in EFFORTS or mode not in ("default", "auto"):
            raise ValueError("effort か mode が不正です")
        cwd = ensure_dir(cwd)
        task = Task({"id": uuid.uuid4().hex[:12], "title": prompt.strip().splitlines()[0][:80],
                     "cwd": cwd, "effort": effort, "mode": mode, "created": time.time()})
        with self.lock:
            self.tasks[task.id] = task
        self.send(task, prompt)
        return task

    def send(self, task, prompt):
        """停止中なら新しいターンを始め、実行中なら途中指示として積む"""
        with task.lock:
            if task.status in ("queued", "running", "waiting"):
                task.notes.append(prompt)
                return
            task.cancel.clear()
            task.emit("user", text=prompt)
            task.status = "queued"
            task.publish({"type": "status", "status": "queued"})
        task.save()
        threading.Thread(target=self._run, args=(task, prompt), daemon=True).start()

    def _run(self, task, prompt):
        while not self.slots.acquire(timeout=0.5):
            if task.cancel.is_set():
                task.set_status("stopped")
                return
        status = "error"
        try:
            while prompt and not task.cancel.is_set():
                task.set_status("running")
                status = self._turn(task, prompt)
                # 終了間際に届いた指示は次のターンにする
                with task.lock:
                    prompt = "\n".join(task.notes) if status == "done" else ""
                    task.notes = []
                    if prompt:
                        task.emit("user", text=prompt)
        except agent.Cancelled:
            status = "stopped"
            task.emit("notice", text="停止しました")
        except Exception as e:
            status = "stopped" if task.cancel.is_set() else "error"
            task.emit("notice", text="停止しました" if task.cancel.is_set() else f"エラー: {e}")
        finally:
            with task.lock:
                for parts in task.partial.values():
                    parts.clear()
                task.agent = None
            self.slots.release()
            task.set_status("stopped" if task.cancel.is_set() else status)

    def _turn(self, task, prompt):
        ensure_dir(task.cwd)  # 会話の後で消されていても続けられる
        server = agent.Server(self.inference.port, self.inference.context)
        server.model = self.inference.model
        server.cancel = task.cancel
        runner = WebAgent(task, server)
        with task.lock:
            task.agent = runner
        try:
            return "done" if runner.run_task(prompt) else "error"
        finally:
            task.history = runner.history  # 圧縮でリストが差し替わることがある
            repair_history(task.history)
            server.close_session(runner.session_id)  # 待機中の会話に推論の枠を持たせない
            browser.close(runner.tools)

    def activity(self, query):
        """動いているタスク (無ければ直近に動いたもの) の状況と、前回以降に生成された文字列"""
        with self.lock:
            tasks = list(self.tasks.values())
        busy = [t for t in tasks if t.status in ("queued", "running", "waiting")]
        other = []
        if self.claude:
            other = self.claude.activity({k: int(v[0]) for k, v in query.items()
                                          if k.startswith(claude_tasks.PREFIX) and v[0].isdigit()})
        if not busy and not other:
            busy = sorted((t for t in tasks if t.activity.log), key=lambda t: -t.activity.since)[:1]
        result = []
        for task in sorted(busy, key=lambda t: t.created):
            since = query.get(task.id, ["0"])[0]
            with task.lock:
                result.append({"id": task.id, "title": task.title, "status": task.status,
                               **task.activity.view(int(since) if since.isdigit() else 0)})
        return {"tasks": result + other, "system": self.system.snapshot()}

    def delete(self, task):
        task.stop()
        with task.lock:
            task.deleted = True
            task.publish({"type": "deleted"})
            for suffix in (".json", ".log.jsonl"):
                try:
                    os.unlink(os.path.join(TASK_DIR, task.id + suffix))
                except FileNotFoundError:
                    pass
        with self.lock:
            self.tasks.pop(task.id, None)


def ensure_dir(path):
    """作業ディレクトリの実パスを返す。無ければ作る"""
    real = os.path.realpath(os.path.expanduser(path))
    try:
        os.makedirs(real, exist_ok=True)
    except OSError as e:
        raise ValueError(f"作業ディレクトリを作れません: {real} ({e.strerror})") from None
    return real


def repair_history(history):
    """中断で応答の無いツール呼び出しが残ると推論サーバーが拒否するので埋める"""
    answered = {m.get("tool_call_id") for m in history if m["role"] == "tool"}
    for i in range(len(history) - 1, -1, -1):
        calls = history[i].get("tool_calls") or []
        missing = [{"role": "tool", "tool_call_id": tc["id"], "content": "エラー: ユーザーが中断しました"}
                   for tc in calls if tc["id"] not in answered]
        history[i + 1:i + 1] = missing


TOKEN_PATH = os.path.expanduser("~/.museagent/web_token")
COOKIE = "museagent_token"
LOGIN_PAGE = """<!doctype html><html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>museagent ログイン</title></head>
<body><form action="/" method="get"><p>トークンを入力してください</p>
<input type="password" name="token" autocomplete="current-password" required autofocus>
<button>ログイン</button></form></body></html>""".encode()


def load_token():
    """ログイン用トークン。無ければ作り、本人だけが読める権限で保存する"""
    try:
        with open(TOKEN_PATH) as f:
            if token := f.read().strip():
                return token
    except FileNotFoundError:
        pass
    token = secrets.token_urlsafe(24)
    os.makedirs(os.path.dirname(TOKEN_PATH), exist_ok=True)
    fd = os.open(TOKEN_PATH, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(token)
    return token


def qr_png(url):
    """URL を QR コードの PNG にする。segno が無ければ None"""
    try:
        import segno
    except ImportError:
        return None
    buffer = io.BytesIO()
    segno.make(url, error="m").save(buffer, kind="png", scale=6, border=4)
    return buffer.getvalue()


class Handler(BaseHTTPRequestHandler):
    app = None
    hosts = set()
    token = ""
    pair_url = None  # tailnet の別のマシンから開く URL (トークン込み)

    def _matches(self, value):
        return bool(self.token) and hmac.compare_digest(value.encode(), self.token.encode())

    def _authorized(self):
        for part in self.headers.get("Cookie", "").split(";"):
            name, _, value = part.strip().partition("=")
            if name == COOKIE and self._matches(value):
                return True
        return False

    def _login(self, token):
        """トークンを Cookie に移して、URL に残らないようにする"""
        self.send_response(303)
        self.send_header("Location", "/")
        self.send_header("Set-Cookie", f"{COOKIE}={token}; Path=/; HttpOnly; SameSite=Lax; Max-Age=2592000")
        self.send_header("Content-Length", "0")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()

    def log_message(self, fmt, *args):
        pass

    def _send(self, status, body, ctype="application/json"):
        if not isinstance(body, bytes):
            body = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", ctype if ctype.startswith("image/") else f"{ctype}; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Security-Policy", "default-src 'self'")
        self.end_headers()
        self.wfile.write(body)

    def _trusted_host(self):
        """DNS リバインディング対策: 知っている名前で呼ばれたときだけ応答する"""
        name = (urlsplit("//" + self.headers.get("Host", "")).hostname or "").lower()
        return name in self.hosts or name.endswith(".ts.net")

    def _task(self, task_id):
        task = self.app.tasks.get(task_id)
        if not task:
            self._send(404, {"error": "タスクがありません"})
        return task

    def do_GET(self):
        if not self._trusted_host():
            return self._send(403, {"error": "許可されていない Host です (--allow-host で追加)"})
        url = urlsplit(self.path)
        given = parse_qs(url.query).get("token", [""])[0]
        if url.path == "/" and self._matches(given):
            return self._login(given)
        if not self._authorized():
            return self._send(401, LOGIN_PAGE, "text/html")
        if url.path == "/qr.png":
            png = qr_png(self.pair_url) if self.pair_url else None
            if not png:
                return self._send(404, {"error": "QR コードを作れません"})
            return self._send(200, png, "image/png")
        if url.path.startswith("/api/uce/") and self.app.uce:
            return self._uce(url.path[len("/api/uce"):] + ("?" + url.query if url.query else ""))
        if url.path == "/api/search" and self.app.traces:
            try:
                run = parse_qs(url.query).get("id")
                traces = self.app.traces
                return self._send(200, traces.detail(int(run[0])) if run else traces.listing())
            except (OSError, ValueError, KeyError, IndexError) as e:
                return self._send(400, {"error": str(e)})
        if url.path in STATIC:
            name, ctype = STATIC[url.path]
            with open(os.path.join(STATIC_DIR, name), "rb") as f:
                return self._send(200, f.read(), ctype)
        if url.path == "/api/state":
            with self.app.lock:
                tasks = sorted((t.meta() for t in self.app.tasks.values()), key=lambda m: -m["created"])
            if self.app.claude:
                tasks = tasks + self.app.claude.listing()
            return self._send(200, {"tasks": tasks, "cwd": os.getcwd(),
                                    "model": self.app.inference.model,
                                    "context": self.app.inference.context, "ui": ui_version(),
                                    "machine": socket.gethostname().removesuffix(".local")})
        m = re.fullmatch(r"/api/media/([0-9a-f]{24}\.jpg)", url.path)
        if m:
            try:
                with open(os.path.join(toolkit.MEDIA_DIR, m[1]), "rb") as f:
                    return self._send(200, f.read(), "image/jpeg")
            except OSError:
                return self._send(404, {"error": "画像がありません"})
        if url.path == "/api/activity":
            return self._send(200, self.app.activity(parse_qs(url.query)))
        if url.path == "/api/settings":
            return self._send(200, {"system_prompt": load_system_prompt(), "base": agent.SYSTEM_PROMPT})
        m = re.fullmatch(r"/api/tasks/(cc-[0-9a-f-]+)/events", url.path)
        if m and self.app.claude:
            if not self.app.claude.get(m[1]):
                return self._send(404, {"error": "タスクがありません"})
            return self._follow(m[1])
        m = re.fullmatch(r"/api/tasks/(\w+)/(events|file|image)", url.path)
        if not m or not (task := self._task(m[1])):
            return None if m else self._send(404, {"error": "not found"})
        if m[2] == "events":
            return self._stream(task)
        if m[2] == "image":
            return self._image(task, parse_qs(url.query).get("path", [""])[0])
        return self._file(task, parse_qs(url.query).get("path", [""])[0])

    def _image(self, task, path):
        """報告の Markdown にある図を返す。作業ディレクトリ内の画像だけ"""
        ctype = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                 ".gif": "image/gif", ".webp": "image/webp"}.get(os.path.splitext(path)[1].lower())
        with task.lock:
            written = [str(e["args"].get("path", "")) for e in task.events
                       if e.get("type") == "tool" and e.get("name") in ("write_file", "edit_file")]
        # 図の相対パスは、報告ファイルを書いたサブフォルダが基準のことがある
        bases = [task.cwd] + [os.path.join(task.cwd, os.path.dirname(p)) for p in reversed(written)]
        root = os.path.join(os.path.realpath(task.cwd), "")
        for base in bases if ctype else []:
            real = os.path.realpath(os.path.join(base, path))
            if real.startswith(root) and os.path.isfile(real):
                with open(real, "rb") as f:
                    return self._send(200, f.read(), ctype)
        return self._send(404, {"error": "画像がありません"})

    def _file(self, task, path):
        """作業ディレクトリ内のファイルだけ、テキストとして返す"""
        real = os.path.realpath(os.path.join(task.cwd, path))
        if not real.startswith(os.path.join(task.cwd, "")) or not os.path.isfile(real):
            return self._send(404, {"error": "作業ディレクトリ内のファイルではありません"})
        with open(real, "rb") as f:
            data = f.read(500_000)
        self._send(200, {"content": data.decode("utf-8", "replace")})

    def _stream(self, task):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        message, q = task.subscribe()
        try:
            while True:
                data = ": keepalive" if message is None else "data: " + json.dumps(message, ensure_ascii=False)
                self.wfile.write(f"{data}\n\n".encode())
                self.wfile.flush()
                try:
                    message = q.get(timeout=15)
                except queue.Empty:
                    message = None
        except OSError:
            pass  # 画面が閉じられた
        finally:
            with task.lock:
                task.subscribers.discard(q)

    def _follow(self, task_id):
        """Claude Code の会話を SSE で流す (読むだけ)"""
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            for message in self.app.claude.follow(task_id):
                data = ": keepalive" if message is None else "data: " + json.dumps(message, ensure_ascii=False)
                self.wfile.write(f"{data}\n\n".encode())
                self.wfile.flush()
        except OSError:
            pass  # 画面が閉じられた

    def _uce(self, path, body=None):
        """--uce のときだけ: 概念サービス (別プロセス) へ中継する"""
        req = urllib.request.Request(self.app.uce + path, data=body, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=60) as r:
                return self._send(r.status, r.read())
        except urllib.error.HTTPError as e:
            return self._send(e.code, e.read())
        except OSError:
            return self._send(503, {"error": "概念サービスに接続できません (起動中か停止)"})

    def do_POST(self):
        # 別サイトのページから叩かれないよう、同一オリジンの JSON だけ受ける
        origin = self.headers.get("Origin")
        if (not self._trusted_host()
                or (origin and urlsplit(origin).netloc != self.headers.get("Host"))
                or not self.headers.get("Content-Type", "").startswith("application/json")):
            return self._send(403, {"error": "forbidden"})
        if not self._authorized():
            return self._send(401, {"error": "ログインが必要です"})
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 <= length <= 1_000_000:
                raise ValueError("リクエストが大きすぎます")
            raw = self.rfile.read(length) or b"{}"
            if self.path.startswith("/api/uce/") and self.app.uce:
                return self._uce(self.path[len("/api/uce"):], raw)
            body = json.loads(raw)
            if self.path == "/api/settings":
                text = body.get("system_prompt")
                if not isinstance(text, str) or len(text) > 500_000:
                    raise ValueError("システムプロンプトは50万文字以内の文字列にしてください")
                save_system_prompt(text)
                return self._send(200, {"ok": True})
            if self.path == "/api/tasks":
                prompt = str(body.get("prompt", "")).strip()
                if not prompt:
                    raise ValueError("指示が空です")
                task = self.app.create(prompt, str(body.get("cwd") or os.getcwd()),
                                       body.get("effort", "medium"), body.get("mode", "auto"))
                return self._send(200, {"id": task.id})
            m = re.fullmatch(r"/api/tasks/(\w+)/(message|approve|stop|delete)", self.path)
            if not m:
                return self._send(404, {"error": "not found"})
            if not (task := self._task(m[1])):
                return None
            if m[2] == "message":
                prompt = str(body.get("prompt", "")).strip()
                if not prompt:
                    raise ValueError("指示が空です")
                self.app.send(task, prompt)
            elif m[2] == "approve":
                if not task.reply(body.get("id"), body.get("answer")):
                    return self._send(409, {"error": "この確認はもう有効ではありません"})
            elif m[2] == "stop":
                task.stop()
            else:
                self.app.delete(task)
            return self._send(200, {"ok": True})
        except (ValueError, AttributeError) as e:
            return self._send(400, {"error": str(e)})


def tailscale_ips():
    """100.64.0.0/10 (Tailscale が使う範囲) のアドレスをインターフェースから探す"""
    try:
        out = subprocess.run(["/sbin/ifconfig"], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    return [ip for ip in re.findall(r"inet (100\.\d+\.\d+\.\d+)", out)
            if 64 <= int(ip.split(".")[1]) <= 127]


def main():
    ap = argparse.ArgumentParser(description="museagent Web UI")
    ap.add_argument("--host", action="append", help="待ち受けアドレス (既定: 127.0.0.1 と Tailscale)")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--muse-port", type=int, default=8000)
    ap.add_argument("--model", help="推論サーバーを起動するときに使うローカルの .pte (起動済みならそのまま接続する)")
    ap.add_argument("--uce", action="store_true", help="実験: 概念の可視化 (/uce) を有効にする。uce/.venv が必要")
    ap.add_argument("--uce-port", type=int, default=7870)
    ap.add_argument("--traces", help="実験: 記憶探索の実行ログ (uce/bench2.py の runs/*.jsonl) を /search で表示する。"
                                     "ログには記録の本文が含まれる")
    ap.add_argument("--ctx", type=int, default=524288, help="コンテキスト長 (推論サーバー起動時に適用)")
    ap.add_argument("--allow-host", action="append", default=[], help="Host ヘッダとして許可する名前")
    ap.add_argument("--no-claude", action="store_true",
                    help="Claude Code の会話ログを一覧に出さない (既定では出す。ログの内容はこの UI に届く相手に見える)")
    args = ap.parse_args()

    inference = agent.Server(args.muse_port, args.ctx, args.model)
    inference.start()

    addresses = args.host or ["127.0.0.1", *tailscale_ips()]
    machine = socket.gethostname().lower()
    Handler.app = App(inference)
    if Handler.app.sole:  # 予定を実行するのは置き場を持っている1つだけ
        schedule.Scheduler(Handler.app.run_scheduled).start()
    Handler.hosts = {"localhost", "127.0.0.1", machine, machine.split(".")[0],
                     *addresses, *(h.lower() for h in args.allow_host)} - {"0.0.0.0"}
    if "0.0.0.0" in addresses:
        Handler.hosts.update(tailscale_ips())
        print("警告: 0.0.0.0 は LAN 全体に無認証でシェル実行を公開します")

    if not args.no_claude and os.path.isdir(os.path.expanduser("~/.claude/projects")):
        Handler.app.claude = claude_tasks.ClaudeTasks(Activity)
    service = None
    if args.uce:
        uce_dir = os.path.join(agent.HERE, "uce")
        python = os.path.join(uce_dir, ".venv", "bin", "python")
        service = subprocess.Popen([python, os.path.join(uce_dir, "service.py"), "--port", str(args.uce_port)])
        Handler.app.uce = f"http://127.0.0.1:{args.uce_port}"
        STATIC.update({"/uce": ("uce.html", "text/html"), "/uce.js": ("uce.js", "text/javascript"),
                       "/uce.css": ("uce.css", "text/css")})
    if args.traces:
        Handler.app.traces = SearchTraces(args.traces)
        STATIC.update({"/search": ("search.html", "text/html"), "/search.js": ("search.js", "text/javascript"),
                       "/search.css": ("search.css", "text/css")})
    Handler.token = load_token()
    remote = [a for a in tailscale_ips() if a in addresses or "0.0.0.0" in addresses]
    if remote:
        Handler.pair_url = f"http://{remote[0]}:{args.port}/?token={Handler.token}"
    servers = [ThreadingHTTPServer((host, args.port), Handler) for host in addresses]
    for server in servers:
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        print(f"http://{server.server_address[0]}:{args.port}")
    print(f"ログイン用トークン: {TOKEN_PATH}")
    sys.stdout.flush()

    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda *_: stop.set())
    stop.wait()
    for task in list(Handler.app.tasks.values()):
        task.stop()
    if service:
        service.terminate()


if __name__ == "__main__":
    main()
