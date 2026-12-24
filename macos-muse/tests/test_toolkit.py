"""Tool Registry と画像・動画の読み込みの確認 (推論サーバーは不要、ffmpeg は使う)。

  ../.venv/bin/python -m unittest discover -s tests   (macos-muse/ で実行)
"""
import base64
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import agent  # noqa: E402
import toolkit  # noqa: E402


class Base(unittest.TestCase):
    def setUp(self):
        self.dir = os.path.realpath(tempfile.mkdtemp())
        self.tools = agent.Tools(agent.Permissions("skip", self.dir), 6000, self.dir)
        toolkit.MEDIA_DIR = os.path.join(self.dir, "media")

    def ffmpeg(self, *args):
        subprocess.run(["ffmpeg", "-v", "error", "-y", *args], check=True, cwd=self.dir)


class RegistryTest(Base):
    def test_initial_request_has_core_only(self):
        names = [t["function"]["name"] for t in agent.TOOL_SPECS]
        self.assertIn("tool_search", names)
        self.assertIn("use_tool", names)
        for deferred in ("web_search", "web_fetch", "list_dir"):
            self.assertNotIn(deferred, names)

    def test_search(self):
        names = lambda q: [t.name for t in toolkit.REGISTRY.search(q)]
        self.assertEqual(names("view_media"), ["view_media"])
        self.assertEqual(names("select:web_search,web_fetch"), ["web_search", "web_fetch"])
        self.assertEqual(sorted(names("web")), ["browser", "serve", "web_fetch", "web_search"])
        self.assertIn("notify", names("通知"))
        self.assertEqual(names("zzz"), [])
        self.assertIn("読み込めるツール", self.tools.dispatch("tool_search", {"query": "zzz"}))
        first = json.loads(self.tools.dispatch("tool_search", {"query": "web_fetch"}).splitlines()[0])
        self.assertEqual(first["parameters"]["required"], ["url"])

    def test_argument_errors(self):
        self.assertTrue(self.tools.dispatch("nothing", {}).startswith("エラー"))
        self.assertTrue(self.tools.dispatch("glob", {}).startswith("引数エラー"))
        self.assertTrue(self.tools.dispatch("glob", {"pattern": "*", "bad": 1}).startswith("引数エラー"))
        self.assertTrue(self.tools.dispatch("glob", "x").startswith("引数エラー"))
        self.assertTrue(self.tools.dispatch("finish", {}).startswith("エラー"))

    def test_glob_and_existing_tools(self):
        self.tools.dispatch("write_file", {"path": "a/b.py", "content": "x = 1\n"})
        os.makedirs(os.path.join(self.dir, "node_modules"))
        open(os.path.join(self.dir, "node_modules", "c.py"), "w").close()
        self.assertEqual(self.tools.dispatch("glob", {"pattern": "**/*.py"}), "a/b.py")
        self.assertIn("x = 1", self.tools.dispatch("read_file", {"path": "a/b.py"}))
        self.assertIn("42", self.tools.dispatch("bash", {"command": "echo 42"}))

    def test_timeout_and_cancel(self):
        registry = toolkit.Registry()
        registry.register(toolkit.Tool("slow", "", toolkit.schema(), lambda t: time.sleep(5) or "x", timeout=0.2))
        self.assertIn("終わらなかった", registry.execute(self.tools, "slow", {}))
        event = threading.Event()
        event.set()
        with self.assertRaises(agent.Cancelled):
            registry.execute(self.tools, "slow", {}, event)
        with self.assertRaises(ValueError):
            registry.register(registry.get("slow"))


class MediaTest(Base):
    def test_image(self):
        self.ffmpeg("-f", "lavfi", "-i", "color=c=red:s=3000x1000", "-frames:v", "1", "a.png")
        result = self.tools.dispatch("view_media", {"path": "a.png"})
        self.assertEqual(len(result.images), 1)
        size = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=width,height", "-of", "csv=p=0",
                               result.images[0]], capture_output=True, text=True).stdout.strip()
        self.assertEqual(size, "1568,523")

    def test_image_limit(self):
        a = self.tools_agent()
        image = lambda n: {"type": "image", "path": f"/m/{n}.jpg"}
        tool = lambda start: {"role": "tool", "content": [{"type": "text", "text": "x"}] +
                              [image(i) for i in range(start, start + 4)]}
        a.history = [{"role": "assistant", "content": ""}, tool(0), {"role": "assistant", "content": ""}, tool(4)]
        a.limit_images()
        self.assertEqual(len(a.viewing()), 8)  # 近くて上限内なら書き換えない
        a.history += [{"role": "assistant", "content": ""}, tool(8)]
        a.limit_images()  # 上限超え: まだ見ていない分だけ残す
        a.limit_images()
        self.assertEqual([i["name"] for i in a.viewing()], [f"{n}.jpg" for n in range(8, 12)])
        a.history += [{"role": "assistant", "content": "長い作業 " * 20000}]
        a.limit_images()  # 見終わって遠くなりかけた分は、枚数が少なくても外す
        self.assertEqual(a.viewing(), [])

    def tools_agent(self):
        import agent
        a = agent.Agent.__new__(agent.Agent)
        return a

    def test_video_frames(self):
        self.ffmpeg("-f", "lavfi", "-i", "testsrc=duration=4:size=320x240:rate=10", "v.mp4")
        result = self.tools.dispatch("view_media", {"path": "v.mp4", "frames": 4})
        self.assertEqual(len(result.images), 4)
        self.assertIn("0.50s, 1.50s, 2.50s, 3.50s", result)
        self.assertEqual(len(set(result.images)), 4)
        self.assertTrue(self.tools.dispatch("view_media", {"path": "v.mp4", "start": 9}).startswith("エラー"))

    def test_errors(self):
        self.assertTrue(self.tools.dispatch("view_media", {"path": "none.png"}).startswith("エラー"))
        open(os.path.join(self.dir, "broken.png"), "w").close()
        self.assertTrue(self.tools.dispatch("view_media", {"path": "broken.png"}).startswith("エラー"))
        self.tools.vision = False
        self.assertIn("画像を入力できない", self.tools.dispatch("view_media", {"path": "none.png"}))

    def test_wire_and_estimate(self):
        path = os.path.join(self.dir, "x.jpg")
        with open(path, "wb") as f:
            f.write(b"abc")
        message = {"role": "tool", "content": [{"type": "text", "text": "t"}, {"type": "image", "path": path}]}
        sent = toolkit.wire([message])[0]["content"][1]["image_url"]["url"]
        self.assertEqual(sent, "data:image/jpeg;base64," + base64.b64encode(b"abc").decode())
        self.assertEqual(message["content"][1]["type"], "image")  # 会話の側は参照のまま
        self.assertGreater(agent.estimate_tokens([message]), toolkit.IMAGE_TOKENS)
        self.assertEqual(toolkit.content_text(message["content"]), "t[画像]")


if __name__ == "__main__":
    unittest.main()
