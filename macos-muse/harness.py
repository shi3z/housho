#!/usr/bin/env python3
"""
Muse Glimmer Agent Harness - Simple API for running coding agents on Apple Silicon

Usage:
    # As a module
    from harness import Agent, Server

    server = Server(port=8000)
    server.start()

    agent = Agent(server)
    result = agent.run("Write a Python function to calculate fibonacci numbers")
    print(result)

    # As a script
    ./harness.py -p "Create a simple web server in Python"
    ./harness.py  # Interactive mode
"""

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime
from typing import Optional, Callable

# ============================================================================
# Configuration
# ============================================================================

DEFAULT_PORT = 8000
DEFAULT_CONTEXT = 32768
DEFAULT_EFFORT = "medium"
DEFAULT_MAX_TOKENS = 4096

SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 64}


def log(msg: str, color: str = "90"):
    """Print colored log message"""
    if sys.stdout.isatty():
        print(f"\033[{color}m{msg}\033[0m")
    else:
        print(msg)


# ============================================================================
# Server Management
# ============================================================================

class Server:
    """Manages muse-inference server lifecycle"""

    def __init__(self, port: int = DEFAULT_PORT, context: int = DEFAULT_CONTEXT,
                 dflash: bool = True, model: str = None):
        self.port = port
        self.context = context
        self.dflash = dflash
        self.model = model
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

    def start(self, wait: bool = True) -> "Server":
        """Start the server if not already running"""
        if self.healthy():
            log(f"  Server already running on port {self.port}")
            self._load_model_info()
            return self

        exe = shutil.which("muse-inference")
        if not exe:
            venv_exe = os.path.join(os.path.dirname(__file__), ".venv", "bin", "muse-inference")
            if os.path.exists(venv_exe):
                exe = venv_exe

        if not exe:
            raise RuntimeError("muse-inference not found. Install with: pip install muse-inference")

        cmd = [exe, "serve", "--port", str(self.port), "--context", str(self.context)]

        if not self.dflash:
            cmd.append("--no-dflash")

        cmd.extend(["--helion-attention", "--device-optimized-linears"])

        if self.model:
            cmd.extend(["--model", self.model])

        log(f"  Starting server: {' '.join(cmd)}")

        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True
        )

        if wait:
            self._wait_ready()

        return self

    def _wait_ready(self, timeout: int = 120):
        t0 = time.time()
        while not self.healthy():
            if self.proc and self.proc.poll() is not None:
                raise RuntimeError(f"Server exited with code {self.proc.returncode}")
            if time.time() - t0 > timeout:
                raise RuntimeError("Server startup timeout")
            time.sleep(0.5)

        self._load_model_info()
        log(f"  Server ready ({time.time() - t0:.1f}s)")

    def _load_model_info(self):
        with self._request("/v1/models", timeout=10) as r:
            info = json.load(r)["data"][0]
            self.model = info["id"]
            self.context = info.get("context_length", self.context)

    def stop(self):
        """Stop the server if we started it"""
        if self.proc and self.proc.poll() is None:
            os.killpg(self.proc.pid, signal.SIGTERM)
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)

    def chat(self, messages: list, max_tokens: int = DEFAULT_MAX_TOKENS,
             effort: str = DEFAULT_EFFORT, tools: list = None,
             session_id: str = None, stream_callback: Callable = None) -> dict:
        """
        Send chat completion request

        Returns:
            dict with keys: message, finish_reason, usage, stats
        """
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

        reasoning, content, calls = [], [], {}
        finish, usage = None, {}
        t0, first_token_time = time.time(), None

        try:
            with self._request("/v1/chat/completions", body, timeout=600) as resp:
                for raw in resp:
                    if not raw.startswith(b"data:"):
                        continue
                    data = raw[5:].strip()
                    if data == b"[DONE]":
                        break

                    chunk = json.loads(data)
                    if "error" in chunk:
                        raise RuntimeError(chunk["error"].get("message", str(chunk["error"])))

                    usage = chunk.get("usage") or usage

                    for choice in chunk.get("choices") or []:
                        delta = choice.get("delta") or {}
                        finish = choice.get("finish_reason") or finish

                        if delta.get("reasoning_content"):
                            first_token_time = first_token_time or time.time()
                            reasoning.append(delta["reasoning_content"])
                            if stream_callback:
                                stream_callback("reasoning", delta["reasoning_content"])

                        if delta.get("content"):
                            first_token_time = first_token_time or time.time()
                            content.append(delta["content"])
                            if stream_callback:
                                stream_callback("content", delta["content"])

                        for tc in delta.get("tool_calls") or []:
                            idx = tc.get("index", len(calls))
                            if idx not in calls:
                                calls[idx] = {
                                    "id": "", "type": "function",
                                    "function": {"name": "", "arguments": ""}
                                }
                            slot = calls[idx]
                            slot["id"] = tc.get("id") or slot["id"]
                            fn = tc.get("function") or {}
                            slot["function"]["name"] += fn.get("name") or ""
                            slot["function"]["arguments"] += fn.get("arguments") or ""

        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")
            raise RuntimeError(f"HTTP {e.code}: {detail[:500]}")

        message = {"role": "assistant", "content": "".join(content) or None}
        if reasoning:
            message["reasoning_content"] = "".join(reasoning)
        if calls:
            message["tool_calls"] = [calls[i] for i in sorted(calls)]

        total_time = time.time() - t0
        ttft = first_token_time - t0 if first_token_time else None

        return {
            "message": message,
            "finish_reason": finish or "stop",
            "usage": usage,
            "stats": {
                "total_time": total_time,
                "ttft": ttft,
                "tokens": usage.get("completion_tokens", 0),
                "tok_per_sec": usage.get("completion_tokens", 0) / total_time if total_time > 0 else 0
            }
        }

    def close_session(self, session_id: str):
        """Close a session to free KV cache"""
        try:
            self._request(f"/v1/sessions/{session_id}", method="DELETE", timeout=5).close()
        except OSError:
            pass


# ============================================================================
# Tools
# ============================================================================

def _tool(name: str, description: str, required: list, **props) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": props,
                "required": required
            }
        }
    }

_S = {"type": "string"}
_I = {"type": "integer"}
_B = {"type": "boolean"}

TOOLS = [
    _tool("bash", "Execute shell command and return output",
          ["command"], command=_S, timeout={**_I, "description": "seconds (default 60, max 600)"}),
    _tool("read_file", "Read file with line numbers",
          ["path"], path=_S, offset={**_I, "description": "start line (1-based)"}, limit=_I),
    _tool("write_file", "Create or overwrite file",
          ["path", "content"], path=_S, content=_S),
    _tool("edit_file", "Replace old_string with new_string in file",
          ["path", "old_string", "new_string"], path=_S, old_string=_S, new_string=_S, replace_all=_B),
    _tool("list_dir", "List directory contents",
          [], path=_S),
    _tool("grep", "Search files with regex",
          ["pattern"], pattern=_S, path=_S, glob={**_S, "description": "e.g., *.py"}),
    _tool("finish", "Complete task or ask user for input",
          ["report"], report=_S, needs_user={**_B, "description": "true if user action needed"}),
]

TOOL_NAMES = {t["function"]["name"] for t in TOOLS}


class ToolExecutor:
    """Execute tool calls"""

    def __init__(self, cwd: str = None, output_limit: int = 8000):
        self.cwd = cwd or os.getcwd()
        self.output_limit = output_limit

    def execute(self, name: str, args: dict) -> str:
        if name not in TOOL_NAMES or name == "finish":
            return f"Error: unknown tool {name}"

        try:
            method = getattr(self, name)
            result = method(**args)
        except TypeError as e:
            return f"Argument error: {e}"
        except Exception as e:
            return f"Error: {e}"

        if len(result) > self.output_limit:
            half = self.output_limit // 2
            result = result[:half] + f"\n... [{len(result) - self.output_limit} chars omitted] ...\n" + result[-half:]

        return result

    def bash(self, command: str, timeout: int = 60) -> str:
        timeout = min(int(timeout), 600)
        with tempfile.TemporaryFile(mode="w+", errors="replace") as out:
            proc = subprocess.Popen(
                command, shell=True, cwd=self.cwd,
                stdin=subprocess.DEVNULL,
                stdout=out, stderr=subprocess.STDOUT,
                start_new_session=True
            )
            note = ""
            try:
                proc.wait(timeout=timeout)
                if proc.returncode != 0:
                    note = f"\n[exit code: {proc.returncode}]"
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                note = f"\n[timeout after {timeout}s]"
            out.seek(0)
            return (out.read().strip() or "(no output)") + note

    def read_file(self, path: str, offset: int = 1, limit: int = 400) -> str:
        full_path = os.path.join(self.cwd, path) if not os.path.isabs(path) else path
        with open(full_path, encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
        offset = max(1, int(offset))
        chunk = lines[offset - 1: offset - 1 + int(limit)]
        if not chunk:
            return f"(out of range: file has {len(lines)} lines)"
        body = "".join(f"{i:6d}\t{ln}" for i, ln in enumerate(chunk, offset))
        end = offset + len(chunk) - 1
        if end < len(lines):
            body += f"\n... ({len(lines)} lines total, showing up to line {end})"
        return body

    def write_file(self, path: str, content: str) -> str:
        full_path = os.path.join(self.cwd, path) if not os.path.isabs(path) else path
        if os.path.dirname(full_path):
            os.makedirs(os.path.dirname(full_path), exist_ok=True)
        with open(full_path, "w", encoding="utf-8") as f:
            f.write(content)
        return f"Wrote {len(content)} chars to {path}"

    def edit_file(self, path: str, old_string: str, new_string: str, replace_all: bool = False) -> str:
        full_path = os.path.join(self.cwd, path) if not os.path.isabs(path) else path
        with open(full_path, encoding="utf-8") as f:
            src = f.read()
        n = src.count(old_string) if old_string else 0
        if n == 0:
            return "Error: old_string not found in file"
        if n > 1 and not replace_all:
            return f"Error: old_string matches {n} locations. Use replace_all=true or make it unique."
        with open(full_path, "w", encoding="utf-8") as f:
            f.write(src.replace(old_string, new_string, -1 if replace_all else 1))
        return f"Edited {path} ({n if replace_all else 1} replacement(s))"

    def list_dir(self, path: str = ".") -> str:
        full_path = os.path.join(self.cwd, path) if not os.path.isabs(path) else path
        entries = []
        for e in sorted(os.listdir(full_path)):
            if e.startswith(".") and e not in (".env", ".gitignore"):
                continue
            if os.path.isdir(os.path.join(full_path, e)):
                entries.append(e + "/")
            else:
                entries.append(e)
        return "\n".join(entries) or "(empty directory)"

    def grep(self, pattern: str, path: str = ".", glob: str = None) -> str:
        full_path = os.path.join(self.cwd, path) if not os.path.isabs(path) else path
        cmd = ["grep", "-rnIE", "--max-count=20"]
        cmd += [f"--exclude-dir={d}" for d in (".git", "node_modules", "__pycache__", ".venv")]
        if glob:
            cmd.append(f"--include={glob}")
        r = subprocess.run(cmd + ["-e", pattern, "--", full_path],
                          capture_output=True, text=True, errors="replace", timeout=30)
        if r.returncode > 1:
            return f"Error: {r.stderr.strip()}"
        lines = r.stdout.splitlines()
        if len(lines) > 100:
            lines = lines[:100] + [f"... ({len(lines) - 100} more)"]
        return "\n".join(lines) or "No matches"


# ============================================================================
# Agent
# ============================================================================

SYSTEM_PROMPT = """You are a capable coding agent. Use tools to autonomously complete the user's task.

Environment: macOS (Apple Silicon), shell=zsh, cwd={cwd}
Date: {today}

Guidelines:
- Make a short plan then implement immediately
- Use grep/read_file before modifying existing code
- Use edit_file for partial edits, write_file for new files
- After changes, run or test to verify
- Call finish when done or when user input is needed
- Never claim completion without actual verification"""


class Agent:
    """Coding agent that uses tools to complete tasks"""

    def __init__(self, server: Server, effort: str = DEFAULT_EFFORT, cwd: str = None):
        self.server = server
        self.effort = effort
        self.cwd = cwd or os.getcwd()
        self.tools = ToolExecutor(self.cwd)
        self.session_id = None
        self.history = []
        self._new_session()

    def _new_session(self):
        if self.session_id:
            self.server.close_session(self.session_id)
        self.session_id = f"agent-{uuid.uuid4().hex[:12]}"

    def _system_message(self) -> dict:
        return {
            "role": "system",
            "content": SYSTEM_PROMPT.format(
                cwd=self.cwd,
                today=datetime.now().strftime("%Y-%m-%d")
            )
        }

    def reset(self):
        """Clear history and start new session"""
        self.history = []
        self._new_session()

    def run(self, task: str, max_rounds: int = 50,
            stream: bool = True, verbose: bool = True) -> Optional[str]:
        """
        Run a task to completion

        Args:
            task: The task description
            max_rounds: Maximum number of agent turns
            stream: Whether to stream output
            verbose: Whether to print progress

        Returns:
            The final report from the agent, or None if failed
        """
        self.history.append({"role": "user", "content": task})

        def stream_callback(kind, text):
            if stream and verbose:
                color = "90" if kind == "reasoning" else "36"
                if sys.stdout.isatty():
                    sys.stdout.write(f"\033[{color}m{text}\033[0m")
                else:
                    sys.stdout.write(text)
                sys.stdout.flush()

        for round_num in range(max_rounds):
            messages = [self._system_message()] + self.history

            result = self.server.chat(
                messages,
                max_tokens=min(8192, self.server.context // 4),
                effort=self.effort,
                tools=TOOLS,
                session_id=self.session_id,
                stream_callback=stream_callback if stream else None
            )

            if stream and verbose:
                print()  # newline after streaming

            message = result["message"]
            stats = result["stats"]

            if verbose:
                log(f"  [round {round_num + 1} | {stats['tokens']} tok | {stats['total_time']:.1f}s | {stats['tok_per_sec']:.1f} tok/s]")

            calls = message.get("tool_calls") or []

            if not calls and not message.get("content"):
                if verbose:
                    log("  [empty response, retrying]", "33")
                self.history.append({"role": "user", "content": "(empty response - continue)"})
                continue

            self.history.append(message)

            if not calls:
                self.history.append({"role": "user", "content": "(no tool call - call finish when done)"})
                continue

            for tc in calls:
                name = tc["function"]["name"]
                try:
                    args = json.loads(tc["function"]["arguments"] or "{}")
                except json.JSONDecodeError:
                    args = {}

                if name == "finish":
                    report = args.get("report", "(no report)")
                    if verbose:
                        print(f"\n{'=' * 60}")
                        print(report)
                        print('=' * 60)
                    return report

                if verbose:
                    args_preview = ", ".join(f"{k}={str(v)[:50]!r}" for k, v in args.items())
                    log(f"  → {name}({args_preview})", "33")

                output = self.tools.execute(name, args)

                if verbose:
                    preview = output[:200] + "..." if len(output) > 200 else output
                    log(f"    {preview.replace(chr(10), chr(10) + '    ')}", "90")

                self.history.append({
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "content": output
                })

        if verbose:
            log("  [max rounds reached]", "31")
        return None


# ============================================================================
# CLI
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="Muse Glimmer Agent Harness")
    parser.add_argument("-p", "--prompt", help="One-shot task (non-interactive)")
    parser.add_argument("-C", "--cwd", help="Working directory")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--effort", default=DEFAULT_EFFORT,
                       choices=["low", "medium", "high", "xhigh"])
    parser.add_argument("--no-dflash", action="store_true",
                       help="Disable DFlash (better for parallel, worse for single)")
    parser.add_argument("--quiet", action="store_true", help="Minimal output")
    args = parser.parse_args()

    if args.cwd:
        os.chdir(args.cwd)

    server = Server(port=args.port, dflash=not args.no_dflash)

    try:
        server.start()
    except RuntimeError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    agent = Agent(server, effort=args.effort)

    if args.prompt:
        result = agent.run(args.prompt, verbose=not args.quiet)
        sys.exit(0 if result else 1)

    # Interactive mode
    print("Muse Glimmer Agent (type 'exit' to quit)")
    print(f"  Model: {server.model} | Context: {server.context} | Effort: {args.effort}")

    while True:
        try:
            task = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not task:
            continue
        if task.lower() in ("exit", "quit", "/exit", "/quit"):
            break
        if task == "/reset":
            agent.reset()
            print("  Session reset")
            continue

        try:
            agent.run(task)
        except KeyboardInterrupt:
            print("\n  (interrupted)")
        except Exception as e:
            print(f"\n  Error: {e}")


if __name__ == "__main__":
    main()
