"""Layered shared prompt, own notes, memory index and sleep in housho-code. No server needed."""
import os, sys, tempfile, time, types

home = tempfile.mkdtemp()
os.environ["HOUSHO_HOME"] = home
os.environ.pop("HOUSHO_CTX_MODE", None)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "cli"))
import housho_code as H
import memory_ctx as M

os.makedirs(f"{home}/prompt/研究部")
for name, text in (("common", "全社の決まり"), ("研究部", "部の決まり"), ("研究部/第一課", "課の決まり")):
    open(f"{home}/prompt/{name}.md", "w").write(text)
os.environ["HOUSHO_ORG"] = "研究部/第一課"

# the shared part is identical for two agents in different directories, layered from wide to narrow
a = H.system_prompt("/tmp/x")
assert a == H.system_prompt("/tmp/y") and "/tmp/x" not in a
assert a.index("全社の決まり") < a.index("部の決まり") < a.index("課の決まり")
assert M.layers(home, "../../etc") == M.SEP + "全社の決まり"
shared = M.layers(home, "研究部/第一課")
cut = [a.encode()[:n].decode() for n in M.marks(a, shared)]      # before the layers, after company, after department
assert len(cut) == 3 and "全社" not in cut[0] and cut[1].endswith("全社の決まり") and cut[2].endswith("部の決まり") and "課の" not in cut[2]

# notes are private, survive a new conversation, and belong to one agent
meta = {"cwd": "/tmp/x", "created": time.time()}
args = types.SimpleNamespace(user_id="alice", cwd="/tmp/x", max_tokens=10, reasoning="low", no_escalate=True, no_task=False)
H.remember(args, "s1", meta)
tools = H.Tools("/tmp/x"); tools.memory_key = meta["memory_key"]
assert tools.run("note", {"text": "毎朝9時に報告する約束"}).startswith("noted")
assert oct(os.stat(M.notes_path(home, "alice")).st_mode & 0o777) == "0o600"
H.save("s1", meta, [{"role": "user", "content": "前の仕事の話"}])
H.save("s9", {"memory_key": "bob"}, [{"role": "user", "content": "bobの秘密"}])
H.remember(args, "s2", meta)
assert "毎朝9時" in args.memory_block and "前の仕事の話" in args.memory_block and "bob" not in args.memory_block
body = H.build_body(args, "s2", [{"role": "user", "content": "こんにちは"}], {})
assert [m["role"] for m in body["messages"]] == ["system", "user", "assistant", "user"]
assert body["messages"][-1]["content"] == "こんにちは" and "毎朝9時" not in body["messages"][0]["content"]


def talk(chars):
    out = [{"role": "user", "content": "do it"}]
    for i in range(6):
        out += [{"role": "assistant", "content": "", "tool_calls": [{"id": f"c{i}", "type": "function", "function": {"name": "bash", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": f"c{i}", "content": f"out {i}\n" + "x" * chars}]
    return out


def moved(msgs):
    return sum(m["content"].startswith("[moved out") for m in msgs if m["role"] == "tool")


now = {"created": time.time()}
assert moved(H.sleep_now(args, "s3", talk(20000), dict(now))) == 0                  # ~55k tokens, just started: awake
later = {"created": time.time() - 7 * 3600}
assert moved(H.sleep_now(args, "s3", talk(20000), later)) == 4 and "slept_at" in later   # hours passed: all but the newest two
assert moved(H.sleep_now(args, "s3", talk(2000), {"created": 0})) == 0               # short: not worth it
assert moved(H.sleep_now(args, "s4", talk(50000), dict(now))) == 4                   # long: sleeps at once
os.environ["HOUSHO_CTX_MODE"] = "compact"
assert moved(H.sleep_now(args, "s5", talk(50000), dict(now))) == 0
del os.environ["HOUSHO_CTX_MODE"]
assert moved(H.sleep_now(args, "s6", talk(2000), dict(now), force=True)) == 4        # /sleep
assert "forgotten" in M.index(home, "alice", "s4")
assert "note" in H.READ_ONLY and "note" in H.KNOWN_TOOLS
open(f"{home}/notes_dir", "w").write(home + "/shared\n")
assert M.notes_path(home, "alice") == home + "/shared/alice.notes.md"
os.remove(f"{home}/notes_dir")
print("ALL PASSED")
