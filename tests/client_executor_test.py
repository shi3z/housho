"""CPU only, standard library only: the harness client against a stub of housho-serve's session API.
    python3 tests/client_executor_test.py [sessions=40]
Every session gets one command, runs it (0.1 s) and posts the result while its next long poll is already parked in
the server (the stub answers a poll after 2 s unless the session's result arrives first; housho-serve: 20 s).
With asyncio's default executor (min(32, cores + 4) threads per process) and more sessions than threads, the POSTs
queue behind the parked polls; with the per-session threads of housho_client they do not."""
import asyncio
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "benchmarks/harness"))
from housho_client import run_session_async  # noqa: E402

WAIT_S = 2.0
S = {}                       # session id -> {"polls": n, "done": Event}
LOCK = threading.Lock()


class Stub(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, *a):
        pass

    def _send(self, obj):
        b = json.dumps(obj).encode()
        self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        if self.path == "/v1/sessions":
            with LOCK:
                sid = f"s{len(S)}"; S[sid] = {"polls": 0, "done": threading.Event()}
            return self._send({"id": sid})
        sid = self.path.split("/")[3]
        S[sid]["output"] = body["output"]; S[sid]["done"].set()
        self._send({})

    def do_GET(self):
        sid = self.path.split("/")[3].split("?")[0]
        if not self.path.split("?")[0].endswith("/next"):
            return self._send({"result": {}, "trace": []})
        with LOCK:
            S[sid]["polls"] += 1; first = S[sid]["polls"] == 1
        if first:
            return self._send({"type": "exec", "call_id": 1, "command": "true", "timeout_s": 5})
        if S[sid]["done"].wait(WAIT_S):
            return self._send({"type": "done", "result": {"status": "ok", "output": S[sid]["output"]}})
        self._send({"type": "none"})

    def do_DELETE(self):
        self._send({})


class Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 1024


async def run(base, n):
    async def execute(command, timeout_s):
        await asyncio.sleep(0.1)
        return 0, "out"

    async def one():
        t0 = time.time()
        res, _ = await run_session_async(base, "x", execute)
        assert res["output"] == "out"
        return time.time() - t0
    return sorted(await asyncio.gather(*[one() for _ in range(n)]))


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    srv = Server(("127.0.0.1", 0), Stub)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    default_threads = min(32, (os.cpu_count() or 1) + 4)
    out = {}
    for name, v in (("per_session", "4"), ("shared_default", "0")):
        os.environ["HOUSHO_CLIENT_THREADS"] = v
        S.clear()
        d = asyncio.run(run(base, n))
        out[name] = d
        print(f"{name:15} sessions {n}: session time min {d[0]:.2f} s  median {d[len(d) // 2]:.2f} s  max {d[-1]:.2f} s")
    assert out["per_session"][-1] < 1.5, "per-session threads: a result waited behind another session's poll"
    if n > default_threads:
        assert out["shared_default"][-1] >= WAIT_S * 0.95, "expected the shared executor to stall with more sessions than threads"
        print(f"shared default executor ({default_threads} threads) stalled as predicted; per-session threads did not")
    print("OK")


if __name__ == "__main__":
    main()
