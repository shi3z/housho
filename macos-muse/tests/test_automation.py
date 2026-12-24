"""Memory / Schedule / Notify の確認 (推論サーバーは不要)。通知は実際に送る。"""
import json
import os
import sys
import tempfile
import unittest
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import agent  # noqa: E402
import memory_tools  # noqa: E402
import schedule  # noqa: E402


class Base(unittest.TestCase):
    def setUp(self):
        self.dir = os.path.realpath(tempfile.mkdtemp())
        self.tools = agent.Tools(agent.Permissions("auto", self.dir), 12000, self.dir)
        memory_tools.STORE = os.path.join(self.dir, "records.jsonl")
        memory_tools.TASKS = os.path.join(self.dir, "tasks")
        memory_tools.CLAUDE = os.path.join(self.dir, "claude")
        schedule.DIR = os.path.join(self.dir, "schedule")
        schedule.NOTIFICATIONS = os.path.join(self.dir, "notifications.jsonl")

    def run_tool(self, tool, **args):
        return self.tools.dispatch(tool, args)


@unittest.skipUnless(os.path.exists(memory_tools.LIB), "uce/native/build.sh が未実行")
class MemoryTest(Base):
    def test_write_and_search_all_sources(self):
        self.assertIn("記憶 1", self.run_tool("memory_write", text="利用者は回答を日本語で求める", confidence="stated"))
        self.assertIn("記憶 1", self.run_tool("memory_write", text="利用者は回答を日本語で求める", confidence="stated"))
        os.makedirs(os.path.join(memory_tools.CLAUDE, "p"))
        with open(os.path.join(memory_tools.CLAUDE, "p", "abc.jsonl"), "w") as f:
            f.write(json.dumps({"type": "assistant", "message": {"content": [
                {"type": "text", "text": "ledger_scan.cpp の台帳走査を修正した"}]}}, ensure_ascii=False) + "\n")
        os.makedirs(memory_tools.TASKS)
        with open(os.path.join(memory_tools.TASKS, "t1.json"), "w") as f:
            json.dump({"created": 0, "history": [{"role": "user", "content": "球の体積を可視化するページを作って"}]}, f)
        first = lambda q: self.run_tool("memory_search", query=q).split("\n")[0]
        self.assertIn("claude:abc", first("ledger_scan.cpp"))
        self.assertIn("task:t1", first("体積の可視化"))  # 空白の無い日本語
        self.assertIn("memory:1", first("日本語で回答"))
        self.assertIn("stated", first("日本語で回答"))
        self.assertTrue(self.run_tool("memory_write", text="x", confidence="sure").startswith("引数エラー"))


class ScheduleTest(Base):
    def test_cron(self):
        match = lambda expr, *t: schedule.cron_matches(expr, datetime(*t))
        self.assertTrue(match("0 9 * * *", 2027, 1, 5, 9, 0))
        self.assertFalse(match("0 9 * * *", 2027, 1, 5, 9, 1))
        self.assertTrue(match("*/15 8-10 * * 1-5", 2027, 1, 5, 10, 45))  # 火曜
        self.assertFalse(match("*/15 8-10 * * 1-5", 2027, 1, 3, 10, 45))  # 日曜
        self.assertTrue(match("0 0 * * 7", 2027, 1, 3, 0, 0))
        self.assertTrue(match("0 0 1 * 1", 2027, 1, 4, 0, 0))  # 日か曜日
        for bad in ("* * * *", "61 * * * *", "*/0 * * * *"):
            with self.assertRaises(ValueError):
                schedule.parse_cron(bad)

    def test_add_run_once_pause_restore(self):
        out = self.run_tool("schedule", action="add", prompt="調べる", cron="0 9 * * *")
        job = out.split()[1]
        self.assertIn("同じ予定", self.run_tool("schedule", action="add", prompt="調べる", cron="0 9 * * *"))
        ran = []
        s = schedule.Scheduler(lambda j: ran.append(j["id"]) or ("done", "稼働率 90%"))
        at = datetime(2027, 1, 5, 9, 0)
        for _ in range(2):  # 同じ分に2回確認しても1回だけ
            for t in s.tick(at):
                t.join()
        self.assertEqual(ran, [job])
        self.assertIn("稼働率 90%", self.run_tool("schedule", action="history", id=job))
        self.assertIn("稼働率", open(schedule.NOTIFICATIONS, encoding="utf-8").read())
        self.run_tool("schedule", action="pause", id=job)
        self.assertEqual(s.tick(datetime(2027, 1, 6, 9, 0)), [])
        self.run_tool("schedule", action="resume", id=job)
        self.assertIn("有効", self.run_tool("schedule", action="list"))  # ファイルから読み直す
        self.assertIn("削除", self.run_tool("schedule", action="delete", id=job))
        self.assertEqual(self.run_tool("schedule", action="list"), "予定なし")

    def test_permission_and_arguments(self):
        self.tools.perms = agent.Permissions("default", self.dir)
        self.assertIn("拒否", self.run_tool("schedule", action="add", prompt="x", every=5))
        self.assertTrue(self.run_tool("schedule", action="add", prompt="x").startswith("引数エラー"))
        self.assertTrue(self.run_tool("schedule", action="add", prompt="x", cron="bad").startswith("引数エラー"))


if __name__ == "__main__":
    unittest.main()
