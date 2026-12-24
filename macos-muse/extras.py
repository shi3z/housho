"""MCP (stdio クライアント)、Skill、Task。

MCP サーバーは ~/.housho/mcp.json に {"mcpServers": {名前: {"command", "args", "env"}}} で登録する。
呼び出しごとに起動して終了する (サーバー側に状態は残らない)。
Skill は ~/.housho/skills/<名前>/SKILL.md。
"""
import json
import os
import queue
import re
import subprocess
import threading
import time

MCP_CONFIG = os.path.expanduser("~/.housho/mcp.json")
SKILLS = os.path.expanduser("~/.housho/skills")


# ---------------------------------------------------------------- MCP

class _Client:
    def __init__(self, spec):
        self.proc = subprocess.Popen(
            [spec["command"], *spec.get("args", [])], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, env={**os.environ, **spec.get("env", {})}, start_new_session=True)
        self.lines, self.n = queue.Queue(), 0
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.proc.stdout:
            self.lines.put(line)
        self.lines.put(None)

    def send(self, message):
        self.proc.stdin.write(json.dumps({"jsonrpc": "2.0", **message}) + "\n")
        self.proc.stdin.flush()

    def request(self, method, params, timeout=60):
        self.n += 1
        self.send({"id": self.n, "method": method, "params": params})
        deadline = time.monotonic() + timeout
        while True:
            try:
                line = self.lines.get(timeout=max(0.1, deadline - time.monotonic()))
            except queue.Empty:
                raise RuntimeError(f"MCP サーバーが {method} に応答しない") from None
            if line is None:
                raise RuntimeError("MCP サーバーが終了した")
            try:
                message = json.loads(line)
            except ValueError:
                continue
            if message.get("id") == self.n and ("result" in message or "error" in message):
                if "error" in message:
                    raise RuntimeError(message["error"].get("message", "MCP のエラー"))
                return message["result"]

    def __enter__(self):
        self.request("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                    "clientInfo": {"name": "housho", "version": "0.1"}}, 120)
        self.send({"method": "notifications/initialized"})
        return self

    def __exit__(self, *exc):
        try:
            os.killpg(self.proc.pid, 15)
            self.proc.wait(timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            self.proc.kill()


def mcp(tools, action, server=None, tool=None, arguments=None):
    try:
        with open(MCP_CONFIG, encoding="utf-8") as f:
            servers = json.load(f)["mcpServers"]
    except FileNotFoundError:
        return f"MCP サーバーは登録されていない ({MCP_CONFIG})"
    if action == "servers":
        return "\n".join(servers) or "登録なし"
    if server not in servers:
        return f"エラー: MCP サーバー {server} は登録されていない"
    if action == "tools":
        with _Client(servers[server]) as client:
            found = client.request("tools/list", {})["tools"]
        return "\n".join(json.dumps({"name": t["name"], "description": t.get("description", "")[:200],
                                     "parameters": t.get("inputSchema")}, ensure_ascii=False) for t in found)
    if action == "call":
        if not tool:
            return "引数エラー: call には tool が必要"
        if not tools.perms.check_bash(f"MCP {server}.{tool} {json.dumps(arguments, ensure_ascii=False)[:200]}"):
            return "エラー: ユーザーが実行を拒否しました"
        with _Client(servers[server]) as client:
            result = client.request("tools/call", {"name": tool, "arguments": arguments or {}}, 120)
        text = "\n".join(c.get("text", f"[{c.get('type')}]") for c in result.get("content", []))
        return ("エラー: " if result.get("isError") else "") + (text or "(出力なし)")
    return "引数エラー: action は servers/tools/call"


# ---------------------------------------------------------------- Skill

def skill(tools, action, name=None):
    if action == "list":
        out = []
        for entry in sorted(os.listdir(SKILLS) if os.path.isdir(SKILLS) else []):
            path = os.path.join(SKILLS, entry, "SKILL.md")
            if os.path.isfile(path):
                with open(path, encoding="utf-8", errors="replace") as f:
                    head = f.read(2000)
                m = re.search(r"^description:\s*(.+)$", head, re.M)
                out.append(f"{entry}: {m.group(1) if m else head.strip().splitlines()[0][:100]}")
        return "\n".join(out) or f"スキルなし ({SKILLS})"
    if action == "read":
        if not re.fullmatch(r"[A-Za-z0-9_-]+", str(name or "")):
            return "引数エラー: name が不正"
        with open(os.path.join(SKILLS, name, "SKILL.md"), encoding="utf-8", errors="replace") as f:
            return f.read()
    return "引数エラー: action は list/read"


# ---------------------------------------------------------------- Task

STATUSES = ("pending", "in_progress", "done")


def task(tools, action, title=None, id=None, status=None):
    """この会話の中の作業一覧"""
    if tools.todo is None:
        tools.todo = []
    if action == "add" and title:
        tools.todo.append({"title": str(title), "status": "pending"})
    elif action == "update" and status in STATUSES and str(id).isdigit() and 0 < int(id) <= len(tools.todo):
        tools.todo[int(id) - 1]["status"] = status
    elif action != "list":
        return f"引数エラー: add には title、update には id と status ({'/'.join(STATUSES)})"
    return "\n".join(f"{i}. [{t['status']}] {t['title']}" for i, t in enumerate(tools.todo, 1)) or "作業なし"
