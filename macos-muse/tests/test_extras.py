"""MCP / Skill / Task の確認。MCP は公式の filesystem サーバー (npx) があれば実物で確かめる。"""
import json
import os
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import agent  # noqa: E402
import extras  # noqa: E402


class Base(unittest.TestCase):
    def setUp(self):
        self.dir = os.path.realpath(tempfile.mkdtemp())
        self.tools = agent.Tools(agent.Permissions("auto", self.dir), 12000, self.dir)
        extras.MCP_CONFIG = os.path.join(self.dir, "mcp.json")
        extras.SKILLS = os.path.join(self.dir, "skills")

    def run_tool(self, tool_name, **args):
        return self.tools.dispatch(tool_name, args)


class SkillTaskTest(Base):
    def test_skill_and_task(self):
        self.assertIn("スキルなし", self.run_tool("skill", action="list"))
        os.makedirs(os.path.join(extras.SKILLS, "demo"))
        with open(os.path.join(extras.SKILLS, "demo", "SKILL.md"), "w") as f:
            f.write("---\ndescription: 試験用\n---\n手順")
        self.assertEqual(self.run_tool("skill", action="list"), "demo: 試験用")
        self.assertIn("手順", self.run_tool("skill", action="read", name="demo"))
        self.assertTrue(self.run_tool("skill", action="read", name="../x").startswith("引数エラー"))
        self.run_tool("task", action="add", title="調査")
        self.assertEqual(self.run_tool("task", action="update", id=1, status="done"), "1. [done] 調査")


@unittest.skipUnless(shutil.which("npx"), "npx が無い")
class McpTest(Base):
    def test_official_filesystem_server(self):
        with open(os.path.join(self.dir, "hello.txt"), "w") as f:
            f.write("from-mcp")
        with open(extras.MCP_CONFIG, "w") as f:
            json.dump({"mcpServers": {"fs": {"command": "npx",
                                             "args": ["-y", "@modelcontextprotocol/server-filesystem", self.dir]}}}, f)
        self.assertEqual(self.run_tool("mcp", action="servers"), "fs")
        self.assertIn('"read_text_file"', self.run_tool("mcp", action="tools", server="fs"))
        out = self.run_tool("mcp", action="call", server="fs", tool="read_text_file",
                            arguments={"path": os.path.join(self.dir, "hello.txt")})
        self.assertEqual(out, "from-mcp")
        self.assertTrue(self.run_tool("mcp", action="call", server="fs", tool="read_text_file",
                                      arguments={"path": "/etc/hosts"}).startswith("エラー"))


if __name__ == "__main__":
    unittest.main()
