"""サブエージェントの並列実行、予算、中止の確認。推論サーバーは決まった応答を返す代役。"""
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import agent  # noqa: E402
import subagent  # noqa: E402

state = {"active": 0, "peak": 0, "sessions": set(), "deleted": set(), "busy_once": False}
lock = threading.Lock()


class Fake(BaseHTTPRequestHandler):
    def do_DELETE(self):
        state["deleted"].add(self.path.rsplit("/", 1)[1])
        self.send_response(200)
        self.end_headers()

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        task = next(m["content"] for m in body["messages"] if m["role"] == "user")
        with lock:
            if state["busy_once"]:
                state["busy_once"] = False
                self.send_response(429)
                self.end_headers()
                return
            state["sessions"].add(body["session_id"])
            state["active"] += 1
            state["peak"] = max(state["peak"], state["active"])
        time.sleep(0.3)
        with lock:
            state["active"] -= 1
        if task.startswith("loop"):  # finish を呼ばずに、毎回違うコマンドを出し続ける
            name, args = "bash", {"command": f"echo {len(body['messages'])}"}
        else:
            name, args = "finish", {"report": "done: " + task.split("\n")[0]}
        chunk = {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c", "function": {
            "name": name, "arguments": json.dumps(args)}}]}, "finish_reason": "tool_calls"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}
        self.send_response(200)
        self.end_headers()
        self.wfile.write(f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode())

    def log_message(self, *args):
        pass


class SubagentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        agent.STATE_DIR = tempfile.mkdtemp()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def parent(self):
        d = tempfile.mkdtemp()
        a = agent.Agent(agent.Server(self.server.server_port, 131072), agent.Permissions("auto", d), "low", d)
        a.notices = []
        a.emit = lambda kind, **data: a.notices.append(data.get("text"))
        return a

    def test_parallel_and_sessions(self):
        a = self.parent()
        state.update(peak=0)
        out = a.tools.dispatch("agent", {"tasks": ["A", "B", "C", "D"]})
        for name in "ABCD":
            self.assertIn(f"done: {name}", out)
        self.assertEqual(state["peak"], subagent.PARALLEL)
        self.assertTrue(state["sessions"] <= state["deleted"])  # 使ったセッションは全部返す
        self.assertIn("サブエージェント1: 完了", a.notices)

    def test_waits_when_sessions_are_full(self):
        state["busy_once"] = True
        self.assertIn("done: A", self.parent().tools.dispatch("agent", {"tasks": ["A"]}))
        self.assertFalse(state["busy_once"])

    def test_budget(self):
        rounds, subagent.MAX_ROUNDS = subagent.MAX_ROUNDS, 2
        try:
            self.assertIn("予算超過", self.parent().tools.dispatch("agent", {"tasks": ["loop"]}))
        finally:
            subagent.MAX_ROUNDS = rounds

    def test_cancel(self):
        a = self.parent()
        a.tools.cancel = threading.Event()
        threading.Timer(0.5, a.tools.cancel.set).start()
        start = time.monotonic()
        with self.assertRaises(agent.Cancelled):
            a.tools.dispatch("agent", {"tasks": ["loop", "loop"]})
        self.assertLess(time.monotonic() - start, 3)

    def test_no_recursion_and_arguments(self):
        a = self.parent()
        self.assertTrue(a.tools.dispatch("agent", {"tasks": "x"}).startswith("引数エラー"))
        self.assertTrue(a.tools.dispatch("agent", {"tasks": ["x"] * 7}).startswith("引数エラー"))
        a.tools.subagent = True
        self.assertIn("作れない", a.tools.dispatch("agent", {"tasks": ["x"]}))


if __name__ == "__main__":
    unittest.main()
