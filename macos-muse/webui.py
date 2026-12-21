#!/usr/bin/env python3
"""
Muse Glimmer Web UI - Access agent from any machine on Tailnet

Usage:
    ./webui.py                    # Start on 0.0.0.0:7860
    ./webui.py --port 8080        # Custom port
    ./webui.py --host 127.0.0.1   # Local only

Access from other Tailnet machines:
    http://<tailscale-hostname>:7860
"""

import argparse
import json
import os
import queue
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime
from http.server import HTTPServer, BaseHTTPRequestHandler
from typing import Generator

# ============================================================================
# Configuration
# ============================================================================

MUSE_PORT = 8000
MUSE_CONTEXT = 32768
DEFAULT_EFFORT = "medium"

SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 64}


# ============================================================================
# Muse Server
# ============================================================================

class MuseServer:
    """Manages muse-inference server"""

    def __init__(self, port: int = MUSE_PORT, context: int = MUSE_CONTEXT, dflash: bool = True):
        self.port = port
        self.context = context
        self.dflash = dflash
        self.model = None
        self.origin = f"http://127.0.0.1:{port}"
        self.proc = None
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _request(self, path: str, body: dict = None, method: str = None, timeout: int = 30):
        req = urllib.request.Request(
            self.origin + path,
            method=method,
            data=json.dumps(body).encode() if body else None,
            headers={"Content-Type": "application/json"}
        )
        return self._opener.open(req, timeout=timeout)

    def healthy(self) -> bool:
        try:
            with self._request("/health", timeout=2) as r:
                return r.status == 200
        except OSError:
            return False

    def start(self):
        if self.healthy():
            print(f"[muse] Server already running on port {self.port}")
            self._load_info()
            return

        exe = shutil.which("muse-inference")
        if not exe:
            venv = os.path.join(os.path.dirname(__file__), ".venv", "bin", "muse-inference")
            if os.path.exists(venv):
                exe = venv

        if not exe:
            raise RuntimeError("muse-inference not found")

        cmd = [exe, "serve", "--port", str(self.port), "--context", str(self.context)]
        if not self.dflash:
            cmd.append("--no-dflash")
        cmd.extend(["--helion-attention", "--device-optimized-linears"])

        print(f"[muse] Starting: {' '.join(cmd)}")
        self.proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL,
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                     start_new_session=True)

        t0 = time.time()
        while not self.healthy():
            if self.proc.poll() is not None:
                raise RuntimeError(f"Server exited with code {self.proc.returncode}")
            if time.time() - t0 > 120:
                raise RuntimeError("Server startup timeout")
            time.sleep(0.5)

        self._load_info()
        print(f"[muse] Ready ({time.time() - t0:.1f}s)")

    def _load_info(self):
        with self._request("/v1/models", timeout=10) as r:
            info = json.load(r)["data"][0]
            self.model = info["id"]
            self.context = info.get("context_length", self.context)

    def stop(self):
        if self.proc and self.proc.poll() is None:
            os.killpg(self.proc.pid, signal.SIGTERM)
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)

    def chat_stream(self, messages: list, max_tokens: int, effort: str,
                    tools: list = None, session_id: str = None) -> Generator:
        """Stream chat completion"""
        body = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "reasoning_effort": effort,
            "stream": True,
            "stream_options": {"include_usage": True},
            **SAMPLING
        }
        if tools:
            body["tools"] = tools
        if session_id:
            body["session_id"] = session_id

        with self._request("/v1/chat/completions", body, timeout=600) as resp:
            for raw in resp:
                if raw.startswith(b"data:"):
                    data = raw[5:].strip()
                    if data == b"[DONE]":
                        break
                    yield json.loads(data)

    def close_session(self, session_id: str):
        try:
            self._request(f"/v1/sessions/{session_id}", method="DELETE", timeout=5).close()
        except OSError:
            pass


# ============================================================================
# Tools
# ============================================================================

def _tool(name, desc, required, **props):
    return {"type": "function", "function": {
        "name": name, "description": desc,
        "parameters": {"type": "object", "properties": props, "required": required}}}

_S, _I, _B = {"type": "string"}, {"type": "integer"}, {"type": "boolean"}

TOOLS = [
    _tool("bash", "Execute shell command", ["command"], command=_S, timeout=_I),
    _tool("read_file", "Read file with line numbers", ["path"], path=_S, offset=_I, limit=_I),
    _tool("write_file", "Create or overwrite file", ["path", "content"], path=_S, content=_S),
    _tool("edit_file", "Replace text in file", ["path", "old_string", "new_string"],
          path=_S, old_string=_S, new_string=_S, replace_all=_B),
    _tool("list_dir", "List directory", [], path=_S),
    _tool("grep", "Search with regex", ["pattern"], pattern=_S, path=_S, glob=_S),
    _tool("finish", "Complete task", ["report"], report=_S, needs_user=_B),
]


class ToolRunner:
    def __init__(self, cwd: str):
        self.cwd = cwd

    def run(self, name: str, args: dict) -> str:
        try:
            if name == "bash":
                return self._bash(args.get("command", ""), args.get("timeout", 60))
            elif name == "read_file":
                return self._read(args["path"], args.get("offset", 1), args.get("limit", 400))
            elif name == "write_file":
                return self._write(args["path"], args["content"])
            elif name == "edit_file":
                return self._edit(args["path"], args["old_string"], args["new_string"],
                                  args.get("replace_all", False))
            elif name == "list_dir":
                return self._list(args.get("path", "."))
            elif name == "grep":
                return self._grep(args["pattern"], args.get("path", "."), args.get("glob"))
            else:
                return f"Unknown tool: {name}"
        except Exception as e:
            return f"Error: {e}"

    def _path(self, p: str) -> str:
        return p if os.path.isabs(p) else os.path.join(self.cwd, p)

    def _bash(self, cmd: str, timeout: int) -> str:
        timeout = min(int(timeout), 600)
        with tempfile.TemporaryFile(mode="w+", errors="replace") as out:
            proc = subprocess.Popen(cmd, shell=True, cwd=self.cwd,
                                    stdin=subprocess.DEVNULL, stdout=out,
                                    stderr=subprocess.STDOUT, start_new_session=True)
            note = ""
            try:
                proc.wait(timeout=timeout)
                if proc.returncode != 0:
                    note = f"\n[exit code: {proc.returncode}]"
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                note = f"\n[timeout: {timeout}s]"
            out.seek(0)
            result = out.read().strip() or "(no output)"
            if len(result) > 8000:
                result = result[:4000] + f"\n... [{len(result)-8000} chars] ...\n" + result[-4000:]
            return result + note

    def _read(self, path: str, offset: int, limit: int) -> str:
        with open(self._path(path), encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
        offset = max(1, offset)
        chunk = lines[offset-1:offset-1+limit]
        if not chunk:
            return f"(out of range: {len(lines)} lines)"
        body = "".join(f"{i:6d}\t{ln}" for i, ln in enumerate(chunk, offset))
        if offset + len(chunk) - 1 < len(lines):
            body += f"\n... ({len(lines)} lines total)"
        return body

    def _write(self, path: str, content: str) -> str:
        full = self._path(path)
        os.makedirs(os.path.dirname(full) or ".", exist_ok=True)
        with open(full, "w", encoding="utf-8") as f:
            f.write(content)
        return f"Wrote {len(content)} chars to {path}"

    def _edit(self, path: str, old: str, new: str, all: bool) -> str:
        full = self._path(path)
        with open(full, encoding="utf-8") as f:
            src = f.read()
        n = src.count(old)
        if n == 0:
            return "Error: old_string not found"
        if n > 1 and not all:
            return f"Error: {n} matches, use replace_all=true"
        with open(full, "w", encoding="utf-8") as f:
            f.write(src.replace(old, new, -1 if all else 1))
        return f"Edited {path} ({n if all else 1} replacement)"

    def _list(self, path: str) -> str:
        entries = []
        for e in sorted(os.listdir(self._path(path))):
            if e.startswith(".") and e not in (".env", ".gitignore"):
                continue
            entries.append(e + "/" if os.path.isdir(os.path.join(self._path(path), e)) else e)
        return "\n".join(entries) or "(empty)"

    def _grep(self, pattern: str, path: str, glob: str = None) -> str:
        cmd = ["grep", "-rnIE", "--max-count=20"]
        cmd += [f"--exclude-dir={d}" for d in (".git", "node_modules", "__pycache__", ".venv")]
        if glob:
            cmd.append(f"--include={glob}")
        r = subprocess.run(cmd + ["-e", pattern, "--", self._path(path)],
                          capture_output=True, text=True, errors="replace", timeout=30)
        lines = r.stdout.splitlines()[:100]
        return "\n".join(lines) or "No matches"


# ============================================================================
# Agent Session
# ============================================================================

SYSTEM_PROMPT = """You are a coding agent. Use tools to complete tasks.

Environment: macOS (Apple Silicon), shell=zsh, cwd={cwd}
Date: {today}

Guidelines:
- Plan briefly, then implement
- Use grep/read_file before editing
- Verify changes by running/testing
- Call finish when done"""


class Session:
    def __init__(self, server: MuseServer, cwd: str, effort: str = DEFAULT_EFFORT):
        self.server = server
        self.cwd = cwd
        self.effort = effort
        self.tools = ToolRunner(cwd)
        self.session_id = f"web-{uuid.uuid4().hex[:12]}"
        self.history = []
        self.events = queue.Queue()
        self.running = False

    def system_msg(self):
        return {"role": "system", "content": SYSTEM_PROMPT.format(
            cwd=self.cwd, today=datetime.now().strftime("%Y-%m-%d"))}

    def emit(self, event_type: str, data: dict):
        self.events.put({"type": event_type, **data})

    def run_task(self, task: str):
        self.running = True
        self.history.append({"role": "user", "content": task})
        self.emit("user", {"content": task})

        try:
            self._agent_loop()
        except Exception as e:
            self.emit("error", {"message": str(e)})
        finally:
            self.running = False
            self.emit("done", {})

    def _agent_loop(self, max_rounds: int = 50):
        for round_num in range(max_rounds):
            self.emit("thinking", {"round": round_num + 1})

            messages = [self.system_msg()] + self.history
            reasoning, content, calls = [], [], {}
            usage = {}

            for chunk in self.server.chat_stream(
                messages, max_tokens=4096, effort=self.effort,
                tools=TOOLS, session_id=self.session_id
            ):
                if "error" in chunk:
                    raise RuntimeError(chunk["error"].get("message", str(chunk["error"])))

                usage = chunk.get("usage") or usage

                for choice in chunk.get("choices") or []:
                    delta = choice.get("delta") or {}

                    if delta.get("reasoning_content"):
                        reasoning.append(delta["reasoning_content"])
                        self.emit("reasoning", {"text": delta["reasoning_content"]})

                    if delta.get("content"):
                        content.append(delta["content"])
                        self.emit("content", {"text": delta["content"]})

                    for tc in delta.get("tool_calls") or []:
                        idx = tc.get("index", len(calls))
                        if idx not in calls:
                            calls[idx] = {"id": "", "type": "function",
                                         "function": {"name": "", "arguments": ""}}
                        calls[idx]["id"] = tc.get("id") or calls[idx]["id"]
                        fn = tc.get("function") or {}
                        calls[idx]["function"]["name"] += fn.get("name") or ""
                        calls[idx]["function"]["arguments"] += fn.get("arguments") or ""

            # Build message
            message = {"role": "assistant", "content": "".join(content) or None}
            if reasoning:
                message["reasoning_content"] = "".join(reasoning)
            if calls:
                message["tool_calls"] = [calls[i] for i in sorted(calls)]

            self.emit("stats", {"tokens": usage.get("completion_tokens", 0)})

            if not calls and not message.get("content"):
                self.history.append({"role": "user", "content": "(continue)"})
                continue

            self.history.append(message)

            if not calls:
                self.history.append({"role": "user", "content": "(call finish when done)"})
                continue

            # Execute tools
            for tc in message["tool_calls"]:
                name = tc["function"]["name"]
                try:
                    args = json.loads(tc["function"]["arguments"] or "{}")
                except json.JSONDecodeError:
                    args = {}

                if name == "finish":
                    report = args.get("report", "(done)")
                    self.emit("finish", {"report": report, "needs_user": args.get("needs_user", False)})
                    self.history.append({"role": "tool", "tool_call_id": tc["id"], "content": "OK"})
                    return

                self.emit("tool_call", {"name": name, "args": args})
                result = self.tools.run(name, args)
                self.emit("tool_result", {"name": name, "result": result[:500]})
                self.history.append({"role": "tool", "tool_call_id": tc["id"], "content": result})

        self.emit("max_rounds", {})

    def stop(self):
        self.server.close_session(self.session_id)


# ============================================================================
# Web Server
# ============================================================================

HTML = '''<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Muse Glimmer Agent</title>
<style>
* { box-sizing: border-box; margin: 0; padding: 0; }
body { font-family: -apple-system, system-ui, sans-serif; background: #1a1a2e; color: #eee; height: 100vh; display: flex; flex-direction: column; }
header { background: #16213e; padding: 1rem; border-bottom: 1px solid #0f3460; }
header h1 { font-size: 1.2rem; color: #e94560; }
header .info { font-size: 0.8rem; color: #888; margin-top: 0.3rem; }
main { flex: 1; overflow-y: auto; padding: 1rem; }
.message { margin-bottom: 1rem; padding: 0.8rem; border-radius: 8px; }
.user { background: #0f3460; }
.assistant { background: #1a1a2e; border: 1px solid #333; }
.reasoning { color: #888; font-size: 0.9rem; font-style: italic; margin-bottom: 0.5rem; white-space: pre-wrap; }
.content { white-space: pre-wrap; }
.tool { background: #2d2d44; font-family: monospace; font-size: 0.85rem; padding: 0.5rem; margin: 0.5rem 0; border-radius: 4px; }
.tool-name { color: #e94560; }
.tool-result { color: #888; max-height: 150px; overflow-y: auto; }
.stats { font-size: 0.75rem; color: #666; margin-top: 0.3rem; }
.error { color: #e94560; }
.finish { background: #0f3460; padding: 1rem; border-radius: 8px; border-left: 4px solid #e94560; }
footer { background: #16213e; padding: 1rem; border-top: 1px solid #0f3460; }
.input-row { display: flex; gap: 0.5rem; }
input[type="text"] { flex: 1; padding: 0.8rem; border: 1px solid #333; border-radius: 4px; background: #1a1a2e; color: #eee; font-size: 1rem; }
button { padding: 0.8rem 1.5rem; border: none; border-radius: 4px; background: #e94560; color: white; font-size: 1rem; cursor: pointer; }
button:hover { background: #c73e54; }
button:disabled { background: #666; cursor: not-allowed; }
.cwd-row { display: flex; gap: 0.5rem; margin-bottom: 0.5rem; font-size: 0.9rem; }
.cwd-row input { flex: 1; padding: 0.5rem; }
.thinking { color: #e94560; animation: pulse 1s infinite; }
@keyframes pulse { 0%, 100% { opacity: 1; } 50% { opacity: 0.5; } }
</style>
</head>
<body>
<header>
<h1>🔮 Muse Glimmer Agent</h1>
<div class="info" id="info">Connecting...</div>
</header>
<main id="chat"></main>
<footer>
<div class="cwd-row">
<label>CWD:</label>
<input type="text" id="cwd" value="''' + os.getcwd() + '''">
<select id="effort">
<option value="low">Low</option>
<option value="medium" selected>Medium</option>
<option value="high">High</option>
<option value="xhigh">XHigh</option>
</select>
</div>
<div class="input-row">
<input type="text" id="input" placeholder="Enter task..." autofocus>
<button id="send">Send</button>
</div>
</footer>
<script>
const chat = document.getElementById('chat');
const input = document.getElementById('input');
const send = document.getElementById('send');
const cwd = document.getElementById('cwd');
const effort = document.getElementById('effort');
const info = document.getElementById('info');

let eventSource = null;
let currentMsg = null;

function addMessage(cls) {
    const div = document.createElement('div');
    div.className = 'message ' + cls;
    chat.appendChild(div);
    chat.scrollTop = chat.scrollHeight;
    return div;
}

function connect(sessionId) {
    if (eventSource) eventSource.close();
    eventSource = new EventSource('/events?session=' + sessionId);

    eventSource.onmessage = (e) => {
        const data = JSON.parse(e.data);

        switch(data.type) {
            case 'user':
                addMessage('user').innerHTML = '<b>You:</b> ' + escapeHtml(data.content);
                break;
            case 'thinking':
                currentMsg = addMessage('assistant');
                currentMsg.innerHTML = '<div class="thinking">Thinking (round ' + data.round + ')...</div>';
                break;
            case 'reasoning':
                if (currentMsg) {
                    let r = currentMsg.querySelector('.reasoning');
                    if (!r) {
                        currentMsg.innerHTML = '<div class="reasoning"></div><div class="content"></div>';
                        r = currentMsg.querySelector('.reasoning');
                    }
                    r.textContent += data.text;
                    chat.scrollTop = chat.scrollHeight;
                }
                break;
            case 'content':
                if (currentMsg) {
                    let c = currentMsg.querySelector('.content');
                    if (!c) {
                        currentMsg.innerHTML += '<div class="content"></div>';
                        c = currentMsg.querySelector('.content');
                    }
                    c.textContent += data.text;
                    chat.scrollTop = chat.scrollHeight;
                }
                break;
            case 'tool_call':
                if (currentMsg) {
                    currentMsg.innerHTML += '<div class="tool"><span class="tool-name">' + data.name + '</span>(' + escapeHtml(JSON.stringify(data.args).slice(0,100)) + ')</div>';
                }
                break;
            case 'tool_result':
                if (currentMsg) {
                    const tools = currentMsg.querySelectorAll('.tool');
                    if (tools.length) {
                        tools[tools.length-1].innerHTML += '<div class="tool-result">' + escapeHtml(data.result) + '</div>';
                    }
                }
                break;
            case 'stats':
                if (currentMsg) {
                    currentMsg.innerHTML += '<div class="stats">' + data.tokens + ' tokens</div>';
                }
                break;
            case 'finish':
                const f = addMessage('finish');
                f.innerHTML = '<b>✓ Done:</b><br>' + escapeHtml(data.report);
                send.disabled = false;
                input.disabled = false;
                break;
            case 'error':
                addMessage('assistant').innerHTML = '<div class="error">Error: ' + escapeHtml(data.message) + '</div>';
                send.disabled = false;
                input.disabled = false;
                break;
            case 'done':
                send.disabled = false;
                input.disabled = false;
                break;
        }
    };
}

function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

async function sendTask() {
    const task = input.value.trim();
    if (!task) return;

    input.value = '';
    send.disabled = true;
    input.disabled = true;

    const resp = await fetch('/run', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({task, cwd: cwd.value, effort: effort.value})
    });
    const data = await resp.json();
    connect(data.session);
}

send.onclick = sendTask;
input.onkeypress = (e) => { if (e.key === 'Enter') sendTask(); };

// Get initial info
fetch('/info').then(r => r.json()).then(data => {
    info.textContent = data.model + ' | ctx=' + data.context;
});
</script>
</body>
</html>'''


class WebHandler(BaseHTTPRequestHandler):
    server_instance = None
    sessions = {}

    def log_message(self, format, *args):
        pass  # Suppress logs

    def _json(self, data, status=200):
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())

    def _html(self, content):
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(content.encode())

    def do_GET(self):
        if self.path == "/":
            self._html(HTML)
        elif self.path == "/info":
            self._json({
                "model": self.server_instance.model,
                "context": self.server_instance.context
            })
        elif self.path.startswith("/events"):
            session_id = self.path.split("session=")[-1] if "session=" in self.path else None
            if session_id and session_id in self.sessions:
                self._stream_events(session_id)
            else:
                self._json({"error": "invalid session"}, 400)
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path == "/run":
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length)) if length else {}

            task = body.get("task", "")
            cwd = body.get("cwd", os.getcwd())
            effort = body.get("effort", DEFAULT_EFFORT)

            session = Session(self.server_instance, cwd, effort)
            self.sessions[session.session_id] = session

            # Run in background
            thread = threading.Thread(target=session.run_task, args=(task,), daemon=True)
            thread.start()

            self._json({"session": session.session_id})
        else:
            self.send_error(404)

    def _stream_events(self, session_id):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()

        session = self.sessions[session_id]
        while True:
            try:
                event = session.events.get(timeout=30)
                self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())
                self.wfile.flush()
                if event["type"] in ("done", "error", "finish"):
                    break
            except queue.Empty:
                # Send keepalive
                self.wfile.write(b": keepalive\n\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                break


def main():
    parser = argparse.ArgumentParser(description="Muse Glimmer Web UI")
    parser.add_argument("--host", default="0.0.0.0", help="Bind address (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=7860, help="Web UI port (default: 7860)")
    parser.add_argument("--muse-port", type=int, default=MUSE_PORT, help="Muse inference port")
    parser.add_argument("--no-dflash", action="store_true", help="Disable DFlash")
    args = parser.parse_args()

    # Start muse server
    muse = MuseServer(port=args.muse_port, dflash=not args.no_dflash)
    muse.start()

    WebHandler.server_instance = muse

    # Start web server
    httpd = HTTPServer((args.host, args.port), WebHandler)
    print(f"\n[webui] Running on http://{args.host}:{args.port}")
    print(f"[webui] Access from Tailnet: http://<hostname>:{args.port}\n")

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[webui] Shutting down...")
        httpd.shutdown()
        muse.stop()


if __name__ == "__main__":
    main()
