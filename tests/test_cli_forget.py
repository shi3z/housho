#!/usr/bin/env python3
import os, sys, tempfile
os.environ["HOME"] = tempfile.mkdtemp()
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "cli"))
import housho_code as H

msgs = [{"role": "user", "content": "read the logs"}]
for i in range(5):
    msgs.append({"role": "assistant", "content": "", "tool_calls": [{"id": f"c{i}", "type": "function", "function": {"name": "bash", "arguments": '{"command": "cat %d.log"}' % i}}]})
    msgs.append({"role": "tool", "tool_call_id": f"c{i}", "content": f"log {i}\n" + "x" * 4000 + f"\nSECRET{i}"})
assert H.forget(msgs, 10**6, "s") is msgs
out = H.forget(msgs, 6000, "s")
assert len(out) == len(msgs) and "SECRET0" not in out[2]["content"] and out[-1] == msgs[-1] and out[-3] == msgs[-3]
path = out[2]["content"].split("Full text: ")[1].split(" -- ")[0]
assert open(path).read() == msgs[2]["content"]                          # nothing lost
assert H.forget(out, 6000, "s")[2] == out[2]                            # a pointer is not moved again
assert H.forget(msgs, 6000, "s", stub=False)[2]["content"] == "[removed]"
class A: ctx_limit = 6000
os.environ.pop("HOUSHO_CTX_MODE", None)
assert "moved out of context" in H.trim_context(A, "s", msgs)[2]["content"]            # the default
long = [{"role": r, "content": "word " * 500} for r in ("user", "assistant") * 20]     # nothing to move: digest
assert len(H.trim_context(A, "s", long)) < len(long)
o = H.forget(msgs, 6500, "s", last=frozenset({"c0"}))
assert o[2] == msgs[2] and "moved out" in o[4]["content"]                               # judged needed: goes last
H.ask_model = lambda a, p, n: "2, 9"
assert H.judge(A, msgs) == frozenset({"c1"})
import stat
mode = lambda p: stat.S_IMODE(os.stat(p).st_mode)
assert mode(path) == 0o600 and mode(os.path.dirname(path)) == 0o700 and mode(H.FORGOTTEN) == 0o700
H.count_read_back("s", {"command": "grep SECRET0 " + path}, "SECRET0\n[exit 0]")
H.count_read_back("s", {"command": "grep nothing " + path}, "[exit 1]")
H.count_read_back("s", {"command": "ls"}, "x\n[exit 0]")
st = H.forget_stats()
assert st["read_back"] == 1 and st["read_back_failed"] == 1 and st["files"] > 0 and st["batches"] > 0 and st["digests_after"] >= 1, st
assert st["stored_files"] >= 1 and st["stored_bytes"] > 0 and "not counted" in st["note"]
H.save("perm", {}, msgs)
assert mode(H._own_path("perm")) == 0o600 and mode(H.SESS_DIR) == 0o700
import json, re
assert re.search(r"on \d{4}-\d\d-\d\d \d\d:\d\dZ, \d+ bytes", out[2]["content"])
log = [json.loads(l) for l in open(os.path.join(H.FORGOTTEN, "stats.jsonl"))]
items = [i for e in log if e["event"] == "forget" for i in e["items"]]
assert log[0]["t"] > 0 and {"file": os.path.basename(path), "bytes": len(msgs[2]["content"])} in items
print("forget: ALL PASSED")
