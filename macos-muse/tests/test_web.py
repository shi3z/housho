"""WebSearch / WebFetch / Browser の確認。手元の HTTP サーバーだけを使い、外部には出ない。"""
import http.server
import json
import os
import sys
import tempfile
import threading
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import agent  # noqa: E402
import toolkit  # noqa: E402
import web_tools  # noqa: E402

PAGE = ("<html><head><title>試験 ページ</title></head><body><nav>menu</nav><main>"
        + "<p>本文の段落。</p>" * 200 + "</main></body></html>")
APP = """<html><head><title>app</title></head><body><h1>app</h1><input id=name aria-label=name>
<button onclick="out.textContent='hello '+document.getElementById('name').value">送信</button><p id=out></p>
<script>setTimeout(()=>document.body.insertAdjacentHTML('beforeend','<p>loaded-by-js</p>'),300)</script></body></html>"""


class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith("/search"):
            body, ctype = json.dumps({"results": [{"title": "T", "url": "http://x/", "content": "C"}]}), "application/json"
        else:
            body, ctype = (APP if self.path == "/app" else PAGE), "text/html; charset=utf-8"
        data = body.encode()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


class WebTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.url = f"http://127.0.0.1:{cls.server.server_port}"
        d = tempfile.mkdtemp()
        cls.tools = agent.Tools(agent.Permissions("skip", d), 12000, d)
        toolkit.MEDIA_DIR = os.path.join(d, "media")

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def run_tool(self, tool, **args):
        return self.tools.dispatch(tool, args)

    def test_searxng_provider(self):
        os.environ["HOUSHO_SEARCH_URL"] = self.url
        try:
            self.assertEqual(self.run_tool("web_search", query="q"), "1. T\n   http://x/\n   C")
        finally:
            del os.environ["HOUSHO_SEARCH_URL"]

    def test_fetch_in_parts(self):
        first = self.run_tool("web_fetch", url=self.url + "/page", limit=500)
        self.assertIn("タイトル: 試験 ページ", first)
        self.assertIn("取得日時:", first)
        self.assertIn("続きは offset=500", first)
        self.assertNotIn("menu", first)
        self.assertNotIn("続きは", self.run_tool("web_fetch", url=self.url + "/page", offset=500, limit=10000))

    def test_fetch_rendered(self):
        self.assertNotIn("loaded-by-js\n", self.run_tool("web_fetch", url=self.url + "/app"))
        self.assertIn("loaded-by-js", self.run_tool("web_fetch", url=self.url + "/app", render=True))

    def test_browser(self):
        self.assertIn("先に action=open", self.run_tool("browser", action="snapshot"))
        self.assertIn("HTTP 200 app", self.run_tool("browser", action="open", url=self.url + "/app"))
        self.run_tool("browser", action="type", selector="#name", text="housho")
        self.run_tool("browser", action="click", selector="text=送信")
        self.assertIn("hello housho", self.run_tool("browser", action="snapshot"))
        self.assertIn('"app"', self.run_tool("browser", action="evaluate", script="document.title"))
        self.assertEqual(len(self.run_tool("browser", action="screenshot").images), 1)
        self.assertTrue(self.run_tool("browser", action="click", selector="#none").startswith("エラー"))
        self.assertEqual(self.run_tool("browser", action="close"), "閉じた")


if __name__ == "__main__":
    unittest.main()
