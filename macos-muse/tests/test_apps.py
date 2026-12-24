"""Process と Serve の確認。実際にプロセスを起動し、Tailscale があれば中継も足して外す。

  ../.venv/bin/python -m unittest discover -s tests   (macos-muse/ で実行)
"""
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import agent  # noqa: E402
import apps  # noqa: E402


class Base(unittest.TestCase):
    def setUp(self):
        self.dir = os.path.realpath(tempfile.mkdtemp())
        apps.PROC_DIR = os.path.join(self.dir, "processes")
        apps.APPS_DIR = os.path.join(self.dir, "apps")
        self.tools = agent.Tools(agent.Permissions("skip", self.dir), 6000, self.dir)

    def run_tool(self, tool, **args):
        return self.tools.dispatch(tool, args)


class ProcessTest(Base):
    def test_lifecycle(self):
        out = self.run_tool("process", action="start", command="for i in 1 2 3; do echo line$i; done; echo bad >&2; exit 3")
        pid = out.split()[0].split("=")[1]
        self.assertIn("exited(3)", self.run_tool("process", action="wait", id=pid))
        self.assertEqual(self.run_tool("process", action="logs", id=pid, tail=1), "3: line3")
        self.assertEqual(self.run_tool("process", action="logs", id=pid, grep="line2"), "2: line2")
        self.assertEqual(self.run_tool("process", action="logs", id=pid, offset=2, tail=1), "2: line2")
        self.assertEqual(self.run_tool("process", action="logs", id=pid, stream="err"), "1: bad")
        self.assertIn(pid, self.run_tool("process", action="list"))

    def test_stop_kills_children(self):
        out = self.run_tool("process", action="start", command="sleep 60 & echo $!; wait")
        pid = out.split()[0].split("=")[1]
        time.sleep(0.5)
        child = int(self.run_tool("process", action="logs", id=pid).split(": ")[1])
        self.assertIn("停止しました", self.run_tool("process", action="stop", id=pid))
        time.sleep(0.3)
        self.assertNotEqual(subprocess.run(["ps", "-p", str(child)], capture_output=True).returncode, 0)

    def test_unknown(self):
        self.assertTrue(self.run_tool("process", action="stop", id="../x").startswith("エラー"))


@unittest.skipIf("error" in apps.tailnet(), "Tailscale が使えない")
class ServeTest(Base):
    def test_static_and_backend(self):
        before = apps.serve_config()
        self.assertIn("作成した", self.run_tool("serve", action="create", name="t-static"))
        with open(os.path.join(apps.APPS_DIR, "t-static", "public", "index.html"), "w") as f:
            f.write("hello-static")
        self.run_tool("serve", action="create", name="t-api", command='python3 -m http.server "$PORT" --bind "$HOST"')
        try:
            for name in ("t-static", "t-api"):
                out = self.run_tool("serve", action="start", name=name)
                self.assertIn("このマシンから確認済み", out, out)
            a = json.load(open(os.path.join(apps.APPS_DIR, "t-static", "app.json")))
            b = json.load(open(os.path.join(apps.APPS_DIR, "t-api", "app.json")))
            self.assertNotEqual((a["port"], a["tailnet_port"]), (b["port"], b["tailnet_port"]))
            page = subprocess.run(["curl", "-s", "-m", "20", a["url"]], capture_output=True, text=True).stdout
            self.assertEqual(page, "hello-static")
            self.assertEqual(self.run_tool("serve", action="list").count("running"), 2)
        finally:
            for name in ("t-static", "t-api"):
                self.run_tool("serve", action="delete", name=name)
        self.assertEqual(apps.serve_config(), before)  # 既存の設定は変えない
        self.assertEqual(self.run_tool("serve", action="list"), "アプリなし")

    def test_public_bind_is_refused(self):
        self.run_tool("serve", action="create", name="t-open", command='python3 -m http.server "$PORT" --bind 0.0.0.0')
        out = self.run_tool("serve", action="start", name="t-open")
        self.assertIn("127.0.0.1 以外", out)
        self.assertIn("stopped", self.run_tool("serve", action="status", name="t-open"))


if __name__ == "__main__":
    unittest.main()
