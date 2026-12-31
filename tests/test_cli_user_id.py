#!/usr/bin/env python3
"""Unit tests for --user-id / HOUSHO_USER_ID, fail-closed guard, and 12 memory slash commands in cli/housho_code.py."""
import http.server
import json
import os
import subprocess
import sys
import threading
import types

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "cli"))
import housho_code as hc  # noqa: E402


def main():
    failed = 0

    def check(ok: bool, msg: str):
        nonlocal failed
        print(f"  [{'PASS' if ok else 'FAIL'}] {msg}")
        if not ok:
            failed += 1

    # 1. validate_user_id accepts clean ids & rejects traversal/bad chars
    check(hc.validate_user_id("tsuginosuke-a100-80gb-pcie-qskp") == "tsuginosuke-a100-80gb-pcie-qskp",
          "validate_user_id accepts CFMAIL local-part slug")
    check(hc.validate_user_id("") == "", "validate_user_id returns empty string when unset")
    for bad in ("../evil", "alice/bob", "a b", "root\\x", ".."):
        ok_rej = False
        try:
            hc.validate_user_id(bad)
        except ValueError:
            ok_rej = True
        check(ok_rej, f"validate_user_id rejects invalid id {bad!r}")

    # 2. build_body propagates user_id when set, omits when empty
    a_with = types.SimpleNamespace(cwd="/tmp", no_escalate=False, no_task=False, max_tokens=256, reasoning="low", user_id="agent-ryoko")
    a_without = types.SimpleNamespace(cwd="/tmp", no_escalate=False, no_task=False, max_tokens=256, reasoning="low", user_id="")
    b1 = hc.build_body(a_with, "s1", [{"role": "user", "content": "hi"}], {})
    b2 = hc.build_body(a_without, "s2", [{"role": "user", "content": "hi"}], {})
    check(b1.get("user_id") == "agent-ryoko" and "user_id" not in b2,
          "build_body includes user_id when configured and omits when empty")

    # 3. Fail-closed CLI exit code 2 when --require-user-id / HOUSHO_REQUIRE_USER_ID=1 and no user_id
    cli_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "cli", "housho_code.py")
    env = os.environ.copy()
    env.pop("HOUSHO_USER_ID", None)
    env["HOUSHO_REQUIRE_USER_ID"] = "1"
    r_env = subprocess.run([sys.executable, cli_path, "-p", "hello"], env=env, capture_output=True, text=True)
    check(r_env.returncode == 2 and "HOUSHO_USER_ID" in r_env.stderr,
          "HOUSHO_REQUIRE_USER_ID=1 fails closed (exit 2) when HOUSHO_USER_ID is unset")

    env2 = os.environ.copy()
    env2.pop("HOUSHO_USER_ID", None)
    env2.pop("HOUSHO_REQUIRE_USER_ID", None)
    r_flag = subprocess.run([sys.executable, cli_path, "--require-user-id", "-p", "hello"], env=env2, capture_output=True, text=True)
    check(r_flag.returncode == 2, "--require-user-id fails closed (exit 2) when --user-id is omitted")

    r_bad = subprocess.run([sys.executable, cli_path, "--user-id", "../evil", "-p", "hello"], env=env2, capture_output=True, text=True)
    check(r_bad.returncode == 2 and "invalid user_id" in r_bad.stderr,
          "--user-id rejects path traversal with exit 2")

    # 4. 12 memory slash commands forward command + user_id to /v1/memory/command
    seen = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n).decode("utf-8"))
            seen.append((self.path, body))
            resp = json.dumps({"output": f"ok:{body['command']}:{body['user_id']}"}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

        def log_message(self, *a):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        out = hc.run_memory_command(f"http://127.0.0.1:{port}", "/memory-stats", user_id="agent-qskp", user_token="tok_xyz")
        check(out == "ok:/memory-stats:agent-qskp" and len(seen) == 1 and seen[0][0] == "/v1/memory/command",
              "run_memory_command forwards command and user_id to /v1/memory/command")
        check(len(hc._MEMORY_COMMANDS) == 12, "all 12 memory slash commands registered in housho_code.py")
    finally:
        srv.shutdown()

    # 5. Emergency L2/L3 secret purge tool (scripts/purge_memory_secret.py) redacts & rebuilds events.idx
    import tempfile
    purge_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts", "purge_memory_secret.py")
    with tempfile.TemporaryDirectory() as td:
        ev_dir = os.path.join(td, "history")
        br_dir = os.path.join(td, "brain", "knowledge")
        os.makedirs(ev_dir); os.makedirs(br_dir)
        leaked = "LEAKED_CUSTOM_SECRET_99182"
        ev_path = os.path.join(ev_dir, "events.jsonl")
        md_path = os.path.join(br_dir, "note.md")
        with open(ev_path, "w") as f:
            f.write(json.dumps({"event_id": 1, "timestamp_ms": 1000, "session_id": "s1", "user_id": "u1", "kind": "user", "text": f"hi {leaked}"}) + "\n")
        with open(md_path, "w") as f:
            f.write(f"# Note\n- secret was {leaked}\n")
        r_dry = subprocess.run([sys.executable, purge_script, "--root", td, "--dry-run"], input=leaked + "\n", capture_output=True, text=True)
        r_run = subprocess.run([sys.executable, purge_script, "--root", td], input=leaked + "\n", capture_output=True, text=True)
        ev_after = open(ev_path).read()
        md_after = open(md_path).read()
        idx_after = open(os.path.join(ev_dir, "events.idx")).read()
        check(r_dry.returncode == 0 and r_run.returncode == 0 and
              leaked not in ev_after and "[PURGED_SECRET]" in ev_after and
              leaked not in md_after and "[PURGED_SECRET]" in md_after and
              idx_after.startswith("1\t0\t"),
              "purge_memory_secret.py redacts L2 events.jsonl + L3 *.md and rebuilds events.idx atomically")

    print(f"FAILED ({failed})" if failed else "ALL USER_ID CLI TESTS PASSED")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
