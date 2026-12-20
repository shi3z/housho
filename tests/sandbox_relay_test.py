#!/usr/bin/env python3
"""The harness side of branch sandboxes, end to end, without a model: a stub server speaks the session protocol
and sends the events the runtime sends (commands for the environment, and probe / create / exec / diff / adopt /
drop for sandboxes); the real Harbor adapter (benchmarks/harness/housho_harbor.py) serves them against a throw-away
container. Needs Docker and Harbor's Python (run with the interpreter Harbor is installed in). No GPU.

    <harbor python> tests/sandbox_relay_test.py [output.json]"""
import asyncio, json, os, subprocess, sys, tempfile, threading, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "benchmarks", "harness"))
import housho_harbor

IMAGE = os.environ.get("IMAGE", "ubuntu:24.04")
E = lambda command, **k: dict(command=command, **k)
SCRIPT = [
    E("", op="probe"),                                                      # 0 idle container
    E("", op="create", sandbox=1), E("", op="create", sandbox=2),           # 1 2
    E("echo A > /app/f.txt; echo new > /app/a_only.txt; pwd", op="exec", sandbox=1),   # 3
    E("echo B > /app/f.txt; cat /app/a_only.txt 2>&1", op="exec", sandbox=2),          # 4
    E("cat /app/f.txt; ls /app/a_only.txt 2>&1"),                           # 5 the environment itself
    E("", op="diff", sandbox=1),                                            # 6
    E("", op="adopt", sandbox=1),                                           # 7
    E("cat /app/f.txt /app/a_only.txt"),                                    # 8
    E("cat /app/f.txt", op="exec", sandbox=2),                              # 9
    E("", op="drop", sandbox=1), E("", op="drop", sandbox=2),               # 10 11
    E("true", op="exec", sandbox=2),                                        # 12 dropped: an error, not a hang
    E("nohup perl -e 'use IO::Socket::INET; my $s = IO::Socket::INET->new(LocalAddr => q(127.0.0.1), LocalPort => 7777, Listen => 1) or die; sleep 600' > /dev/null 2>&1 & sleep 1"),                                # 13
    E("", op="probe"),                                                      # 14 live state now
    E("", op="create", sandbox=3), E("", op="drop", sandbox=3),             # 15 16
]
answers, opened = {}, {}

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _send(self, o):
        b = json.dumps(o).encode(); self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def _body(self): return json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0)) or 0) or b"{}")
    def do_POST(self):
        b = self._body()
        if self.path == "/v1/sessions": opened.update(b); return self._send({"id": "stub"})
        answers[b["call_id"]] = b; self._send({"ok": True})
    def do_DELETE(self): self._send({"ok": True})
    def do_GET(self):
        if "/next" in self.path:                                            # one event at a time, in order
            n = len(answers)
            if n < len(SCRIPT) and getattr(self.server, "sent", -1) < n:
                self.server.sent = n
                ev = dict(type="exec", call_id=n, timeout_s=60, **SCRIPT[n]); return self._send(ev)
            if n >= len(SCRIPT): return self._send({"type": "done", "result": {"status": "done", "generated_tokens": 0}})
            import time; time.sleep(0.2); return self._send({"type": "wait"})
        self._send({"result": {}, "trace": []})

class Env:                                                                  # what the adapter uses of a Harbor environment
    def __init__(self, name): self.name = name
    async def exec(self, command, cwd=None, timeout_sec=None, **k):
        a = ["docker", "exec"] + (["-w", cwd] if cwd else []) + [self.name, "bash", "-c", command]
        r = await asyncio.to_thread(lambda: subprocess.run(a, capture_output=True, timeout=timeout_sec or 60))
        return SimpleNamespace(stdout=r.stdout.decode("utf-8", "replace"), stderr=r.stderr.decode("utf-8", "replace"), return_code=r.returncode)

results = []
def check(ok, what, detail=""):
    print(("PASS " if ok else "FAIL ") + what + (f"  [{str(detail)[:200]}]" if detail != "" else ""), flush=True)
    results.append({"check": what, "ok": bool(ok), "detail": str(detail)[:400]})

srv = ThreadingHTTPServer(("127.0.0.1", 0), H); threading.Thread(target=srv.serve_forever, daemon=True).start()
name = "housho-relaytest-" + uuid.uuid4().hex[:8]
subprocess.run(["docker", "run", "-d", "--rm", "--name", name, "--network", "none", "--memory", "1g", "--workdir", "/app", "--entrypoint", "sh", IMAGE, "-c", "sleep infinity"], check=True, stdout=subprocess.DEVNULL)
tmp = tempfile.mkdtemp(prefix="relaytest-", dir=os.environ.get("TMPDIR"))
logs = Path(tmp) / "task__x" / "agent"; logs.mkdir(parents=True)
try:
    subprocess.run(["docker", "exec", name, "sh", "-c", "echo v1 > /app/f.txt"], check=True)
    agent = housho_harbor.HoushoAgent(str(logs), server=f"http://127.0.0.1:{srv.server_port}", mode="BTFR20")
    ctx = SimpleNamespace()
    asyncio.run(asyncio.wait_for(agent.run("stub", Env(name), ctx), 300))
    a = lambda i: (answers[i]["exit_code"], answers[i]["output"])
    check(opened.get("branch_isolation") is True and opened.get("btf") is True and opened.get("btf_eval") == "rule", "the session is opened with branch isolation", {k: opened.get(k) for k in ("branch_isolation", "btf", "btf_eval", "btf_share")})
    check(a(0)[0] == 0, "probe of an idle container: no live state", a(0))
    check(a(1)[0] == 0 and a(2)[0] == 0, "sandboxes are created", (a(1), a(2)))
    check(a(3)[0] == 0 and a(3)[1].strip() == "/app", "a branch command runs in the task's working directory, same absolute path", a(3))
    check("No such file" in a(4)[1], "one branch does not see another's file", a(4))
    check(a(5)[1].split()[0] == "v1" and "No such file" in a(5)[1], "the environment itself does not see a branch's changes", a(5))
    d = json.loads(a(6)[1]); ch = {c["path"]: c["change"] for c in d["changes"]}
    check(ch == {"/app/f.txt": "modified", "/app/a_only.txt": "added"} and "+A" in d["patch"], "diff: the branch's changes and a patch", ch)
    check(a(7)[0] == 0 and a(8)[1].split() == ["A", "new"], "adopt: the branch's files are the environment's", (a(7)[0], a(8)))
    check(a(9)[1].strip() == "B", "the other branch keeps its own view", a(9))
    check(a(10)[0] == 0 and a(11)[0] == 0, "sandboxes are dropped", (a(10), a(11)))
    check(a(12)[0] == -1 and "sandbox error" in a(12)[1], "a command for a dropped sandbox fails; it does not fall through to the environment", a(12))
    check(a(14)[0] >= 1 and "LocalPort => 7777" in a(14)[1], "probe reports running processes (the runtime then does not fork)", a(14))
    log = json.loads((logs / "housho_sandboxes.json").read_text())
    check(log["failed"] is None and [o["op"] for o in log["ops"]].count("create") == 3, "sandbox operations are logged with the trial", [o["op"] for o in log["ops"]])
    left = subprocess.run(["docker", "ps", "--format", "{{.Names}}"], capture_output=True, text=True).stdout
    check("housho-sbx-" + subprocess.run(["docker", "inspect", "-f", "{{.Id}}", name], capture_output=True, text=True).stdout[:12] not in left, "the helper container is removed when the session ends", left.split())
    # an environment this harness cannot address: no sandbox, so the runtime gets -1 and does not fork
    class NoDocker(Env):
        async def exec(self, command, **k):
            if "hostname" in command: return SimpleNamespace(stdout="some-vm\n", stderr="", return_code=0)
            return await super().exec(command, **k)
    answers.clear(); srv.sent = -1; SCRIPT[:] = [E("", op="probe"), E("", op="create", sandbox=1)]
    logs2 = Path(tmp) / "task__y" / "agent"; logs2.mkdir(parents=True)
    asyncio.run(asyncio.wait_for(housho_harbor.HoushoAgent(str(logs2), server=f"http://127.0.0.1:{srv.server_port}", mode="BTFS20").run("stub", NoDocker(name), SimpleNamespace()), 120))
    check(answers[0]["exit_code"] == -1 and answers[1]["exit_code"] == -1, "no sandbox available: probe and create fail (no fork), nothing runs unisolated", (answers[0]["exit_code"], answers[1]["output"][:80]))
    # a session without branch_isolation never gets sandbox operations served
    answers.clear(); srv.sent = -1; SCRIPT[:] = [E("", op="probe")]
    logs3 = Path(tmp) / "task__z" / "agent"; logs3.mkdir(parents=True)
    asyncio.run(asyncio.wait_for(housho_harbor.HoushoAgent(str(logs3), server=f"http://127.0.0.1:{srv.server_port}", mode="AIR").run("stub", Env(name), SimpleNamespace()), 120))
    check(answers[0]["exit_code"] == -1, "a condition without branch isolation has no sandboxes", answers[0])
finally:
    subprocess.run(["docker", "rm", "-f", name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
fails = [r["check"] for r in results if not r["ok"]]
if len(sys.argv) > 1: json.dump({"image": IMAGE, "checks": results, "passed": len(results) - len(fails), "failed": len(fails)}, open(sys.argv[1], "w"), indent=1)
print(f"{len(results) - len(fails)} passed, {len(fails)} failed" + ("" if not fails else f": {fails}"))
sys.exit(1 if fails else 0)
