"""cli/sessions.py and cli/housho_code.py without a server: synthetic Claude Code / Codex / Antigravity sessions are written
into a temporary home, read back, handed over, and the tools and permission rules are checked.   python3 -m pytest tests/test_cli_sessions.py"""
import json, re, os, sqlite3, sys, tempfile, time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "cli"))
import sessions as S          # noqa: E402
import housho_code as H       # noqa: E402


def varint(n):
    out = bytearray()
    while True:
        b = n & 127
        n >>= 7
        out.append(b | (128 if n else 0))
        if not n:
            return bytes(out)

def field_s(f, s):
    d = s.encode() if isinstance(s, str) else s
    return varint(f << 3 | 2) + varint(len(d)) + d

def field_v(f, v):
    return varint(f << 3) + varint(v)


def make_home(tmp):
    cl = os.path.join(tmp, "claude", "projects", "-work-proj"); os.makedirs(cl)
    lines = [
        {"type": "user", "cwd": "/work/proj", "message": {"role": "user", "content": "テストを直して"}},
        {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": "見ます"}, {"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "pytest -x"}}]}},
        {"type": "user", "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "1 failed\n" + "x" * 5000}]}},
        {"type": "assistant", "isSidechain": True, "message": {"role": "assistant", "content": "サブエージェントの話"}},
        {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "thinking", "thinking": "秘密"}, {"type": "text", "text": "直しました"}]}},
    ]
    open(os.path.join(cl, "aaaa1111-0000-0000-0000-000000000001.jsonl"), "w").write("\n".join(json.dumps(l, ensure_ascii=False) for l in lines))
    cx = os.path.join(tmp, "codex", "sessions", "2026", "12", "28"); os.makedirs(cx)
    rows = [
        {"type": "session_meta", "payload": {"id": "bbbb2222-0000-0000-0000-000000000002", "cwd": "/work/proj"}},
        {"type": "response_item", "payload": {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "system rules"}]}},
        {"type": "response_item", "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "<environment_context>x</environment_context>"}]}},
        {"type": "response_item", "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "READMEを読んで"}]}},
        {"type": "response_item", "payload": {"type": "function_call", "name": "shell", "arguments": "{\"command\":\"cat README.md\"}", "call_id": "c1"}},
        {"type": "response_item", "payload": {"type": "function_call_output", "call_id": "c1", "output": "{\"output\":\"# proj\",\"metadata\":{}}"}},
        {"type": "response_item", "payload": {"type": "reasoning", "summary": []}},
        {"type": "response_item", "payload": {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "読みました"}]}},
    ]
    open(os.path.join(cx, "rollout-2026-12-28T00-00-00-bbbb2222-0000-0000-0000-000000000002.jsonl"), "w").write("\n".join(json.dumps(r) for r in rows))
    ag = os.path.join(tmp, "ag", "conversations"); os.makedirs(ag)
    con = sqlite3.connect(os.path.join(ag, "cccc3333-0000-0000-0000-000000000003.db"))
    con.execute("create table steps (idx integer, step_type integer, step_payload blob)")
    user = field_v(1, 14) + field_s(19, field_s(2, "ログを調べて") + field_s(12, "x") + field_s(13, field_s(12, "file:///work/proj")))
    call = field_s(1, "call_1") + field_s(2, "run_command") + field_s(3, "{\"CommandLine\":\"ls\"}")
    model = field_v(1, 15) + field_s(20, field_s(1, "調べます") + field_s(3, "thinking…") + field_s(7, call))
    result = field_v(1, 132) + field_s(5, field_s(4, call)) + field_s(140, field_s(2, "file1\nfile2"))
    done = field_v(1, 15) + field_s(20, field_s(1, "2ファイルありました"))
    for i, p in enumerate([user, model, result, done]):
        con.execute("insert into steps values (?,?,?)", (i, [14, 15, 132, 15][i], p))
    con.commit(); con.close()
    os.environ.update(CLAUDE_CONFIG_DIR=os.path.join(tmp, "claude"), CODEX_HOME=os.path.join(tmp, "codex"), ANTIGRAVITY_HOME=os.path.join(tmp, "ag"))


def roles(s): return [m["role"] for m in s.messages]


def test_readers_and_handoff():
    with tempfile.TemporaryDirectory() as tmp:
        make_home(tmp)
        c = S.load("claude:aaaa1111")
        assert c.cwd == "/work/proj" and c.title == "テストを直して"
        txt = "\n".join(m["content"] for m in c.messages)
        assert "サブエージェント" not in txt and "秘密" not in txt and "[実行: Bash" in txt and "直しました" in txt
        assert "中略" in txt                                           # the 5,000 character result is cut
        x = S.load("codex:bbbb2222")
        assert x.cwd == "/work/proj" and x.title == "READMEを読んで" and "system rules" not in "".join(m["content"] for m in x.messages)
        assert "# proj" in x.messages[-2]["content"] or "# proj" in "".join(m["content"] for m in x.messages)
        a = S.load("antigravity:cccc3333")
        assert a.cwd == "/work/proj" and a.title == "ログを調べて"
        body = "\n".join(m["content"] for m in a.messages)
        assert "run_command" in body and "file1" in body and "2ファイルありました" in body and "thinking" not in body
        for s in (c, x, a):
            h = S.handoff(s, 5000)
            assert h[0]["role"] == "user" and all(h[i]["role"] != h[i + 1]["role"] for i in range(len(h) - 1))
        assert {s.source for s in S.list_sessions()} == {"claude", "codex", "antigravity"}


def test_handoff_budget_digest():
    s = S.Session("claude", "z", "z", "/w")
    for i in range(200):
        s.messages += [{"role": "user", "content": f"依頼{i} " + "あ" * 300}, {"role": "assistant", "content": f"[実行: Bash {{\"command\": \"make {i}\"}}]\n返事{i}"}]
    h = S.handoff(s, 3000)
    total = sum(S.estimate_tokens(m["content"]) for m in h)
    assert total < 3600 and "依頼199" in h[-2]["content"] + h[-1]["content"] and "経緯の要約" in h[0]["content"] and "依頼0" not in h[-1]["content"]


def test_tools_and_permissions():
    with tempfile.TemporaryDirectory() as tmp:
        t = H.Tools(tmp)
        assert "wrote" in t.run("write", {"path": "a/b.txt", "content": "one\ntwo\n"})
        assert "edited" in t.run("edit", {"path": "a/b.txt", "old": "two", "new": "2"})
        assert "not found" in t.run("edit", {"path": "a/b.txt", "old": "zzz", "new": "y"})
        assert "2" in t.run("read", {"path": "a/b.txt"}) and "b.txt:2:2" in t.run("grep", {"pattern": "^2$"}) and "b.txt" in t.run("glob", {"pattern": "**/*.txt"})
        assert "hi" in t.run("bash", {"command": "echo hi"}) and "[exit 3]" in t.run("bash", {"command": "exit 3"})
        assert "error" in t.run("read", {"path": "nope"})
        P = H.Permissions
        assert P("default", [], False).check("read", {})[0] and not P("default", [], False).check("bash", {"command": "ls"})[0]
        assert P("bypassPermissions", [], False).check("bash", {"command": "rm x"})[0]                  # --dangerously-skip-permissions
        assert P("acceptEdits", [], False).check("edit", {})[0] and not P("acceptEdits", [], False).check("bash", {})[0]
        assert not P("plan", [], True).check("write", {})[0]
        al = P("default", ["bash(git status:*)", "write"], False)
        assert al.check("bash", {"command": "git status -s"})[0] and not al.check("bash", {"command": "git push"})[0] and al.check("write", {})[0]


def test_escalate():
    with tempfile.TemporaryDirectory() as tmp:
        fake = os.path.join(tmp, "fakeagy"); open(fake, "w").write("#!/bin/sh\necho \"args: $@\"\n"); os.chmod(fake, 0o755)
        H.ESCALATE_CMD = fake
        out = H.Tools(tmp).run("escalate", {"task": "直して"})
        assert "--dangerously-skip-permissions" in out and "--print 直して" in out and "[agy exit 0]" in out
        assert H.Permissions("default", [], False).check("escalate", {})[0] and not H.Permissions("plan", [], False).check("escalate", {})[0]
        H.ESCALATE_CMD = os.path.join(tmp, "missing")
        assert "not installed" in H.Tools(tmp).run("escalate", {"task": "x"})


def test_compact():
    msgs = []
    for i in range(60):
        msgs += [{"role": "user", "content": f"依頼{i} " + "あ" * 400}, {"role": "assistant", "content": "", "tool_calls": [{"id": f"c{i}", "type": "function", "function": {"name": "bash", "arguments": json.dumps({"command": f"make {i}"})}}]},
                 {"role": "tool", "tool_call_id": f"c{i}", "content": "ok" * 100}, {"role": "assistant", "content": f"終わり{i}"}]
    out = H.compact(msgs, 6000)
    assert sum(H._size(m) for m in out) <= 6000 and out[0]["role"] == "user" and "要約" in out[0]["content"]
    assert out[2]["role"] == "user" and "依頼59" in json.dumps(out[-4:], ensure_ascii=False)         # the tail starts at a user turn
    assert H.compact(msgs[:4], 6000) == msgs[:4]


def test_streaming_and_tool_output():
    import io, contextlib
    events = [("thinking", "考え"), ("thinking", "中"), ("text", "実行します"), ("done", {"role": "assistant", "content": "実行します", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "bash", "arguments": "{\"command\": \"echo one; echo two\"}"}}]})]
    final = [("text", "完了"), ("done", {"role": "assistant", "content": "完了"})]
    seq = [events, final]
    H.chat_stream = lambda url, body, timeout=600: iter(seq.pop(0))
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["HOUSHO_HOME"] = os.path.join(tmp, "hh"); H.SESS_DIR = os.path.join(tmp, "hh", "sessions")
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = H.main(["-p", "--dangerously-skip-permissions", "--cwd", tmp, "--url", "x", "やって"])
        assert rc == 0 and "実行します" in out.getvalue() and "完了" in out.getvalue()
        e = err.getvalue()
        assert "考え中" in e and "▶ bash" in e and "echo one; echo two" in e and "│ one" in e and "│ two" in e and "exit 0" in e
        seq[:] = [[("thinking", "t"), ("done", {"role": "assistant", "content": "x"})]]
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            H.main(["-p", "--output-format", "stream-json", "--cwd", tmp, "--url", "x", "a"])
        kinds = [json.loads(l)["type"] for l in out.getvalue().splitlines()]
        assert kinds == ["thinking", "result"]


def test_clean_and_purpose():
    c = S.clean_text
    assert c('<pasted_content id="9188"> # 開発依頼：サイトを作る\n\nあなたは') == "開発依頼：サイトを作る あなたは"
    assert c("  ## **見出し** と `code`  ") == "見出し と code"
    assert c("あ" * 200, 20) == "あ" * 20 + "…"
    assert c("This session is being continued from a previous conversation that ran out of context.\nSummary:\n1. Primary Request and Intent:\n   ログインを直す\n\n2. Key") .startswith("(続き) ログインを直す")
    assert S.is_noise("<command-name>/clear</command-name>") and S.is_noise("   ") and not S.is_noise("テストを直して")
    assert H.ago(1000.0, 1000.0 + 30) == "たった今" and H.ago(1000.0, 1000.0 + 600) == "10分前" and H.ago(1000.0, 1000.0 + 7300) == "2時間前" and H.ago(1000.0, 1000.0 + 3 * 86400) == "3日前"
    assert H.where("/mnt/ssd/zelpm") == "zelpm" and H.where(os.path.expanduser("~")) == "~"
    h, tl = H.entry_lines(S.Session("claude", "abcdef12-0000", "p", "/mnt/ssd/zelpm", "ログインを直す", 1000.0, last="テストも足して"), 100)
    assert "ログインを直す" in h and "zelpm" in h and "Claude" in h and "abcdef12" not in h and tl == "└ 直近: テストも足して"


def test_no_line_exceeds_the_terminal_width():
    items = _mk(6)
    for s in items:
        s.title = "次回の再起動時でいいからリアルタイムに生成されているトークンを見たい。これでは動いていると" * 2
        s.last = "ベンチマーク終わったんならdeepseek動かしてほしい" * 3
    for cols in (40, 60, 72, 100):
        pk = H.Picker("/mnt/ssd/neptun", loader=lambda a: items)
        for line in pk.render(4, cols):
            plain = re.sub(r"\x1b\[[0-9;]*m", "", line)
            assert H.dw(plain) <= cols - 1, (cols, H.dw(plain), plain)
    assert H.clip("あいう", 5) == "あい" and H.dw("あaい") == 5


def test_peek_purpose_and_last():
    with tempfile.TemporaryDirectory() as tmp:
        make_home(tmp)
        c = S.peek("claude", S._files("claude")[0])
        assert c.title == "テストを直して" and c.cwd == "/work/proj" and c.last == "" and c.id.startswith("aaaa1111")   # a single request: no second line
        a = S.peek("antigravity", S._files("antigravity")[0])
        assert a.title == "ログを調べて" and a.cwd == "/work/proj"


def test_meter_states():
    m = H.Meter("x", "sid1", draw=False)
    ctx = lambda **k: {"contexts": [dict({"owner": {"name": "sid1"}, "job": True, "admitted": True, "decoding": False, "pending": 10000, "evaluated": 0, "generated": 0}, **k),
                                      {"owner": {"name": "other"}, "job": True}, {"owner": {"name": "idle"}, "job": False}]}
    assert "Sending" in m.lines()
    m.feed({"contexts": []}); assert "Sending" in m.lines()
    m.feed(ctx(), 100.0); m.feed(ctx(pending=7000, evaluated=3000), 102.0)
    s = m.lines(102.0)
    assert "Prefill 3.0k/10.0k tok (30%)" in s and "1.5k tok/s" in s and "~5 s left" in s and "1 other running" in s
    m.feed(ctx(decoding=True, pending=1, evaluated=10000, generated=40), 103.0); m.feed(ctx(decoding=True, pending=1, evaluated=10080, generated=80), 104.0)
    assert "Generating 80 tok" in m.lines(104.0) and "tok/s" in m.lines(104.0)
    assert "Waiting for memory" in H.Meter("x", "sid1", False).__class__.lines(_fed(ctx(mem_wait=True)), 1.0)
    assert "Queued" in H.Meter("x", "sid1", False).__class__.lines(_fed(ctx(admitted=False)), 1.0)
    m.usage = {"prompt_tokens": 28000, "completion_tokens": 53, "prompt_tokens_details": {"cached_tokens": 1000}}
    m.first_output = m.t0 + 2.0
    assert "input 28.0k tok (1.0k cached)" in m.summary() and "generated 53 tok" in m.summary()


def _fed(live):
    m = H.Meter("x", "sid1", draw=False); m.feed(live); return m


def test_picker():
    with tempfile.TemporaryDirectory() as tmp:
        make_home(tmp)
        os.environ["HOUSHO_HOME"] = os.path.join(tmp, "hh"); H.SESS_DIR = os.path.join(tmp, "hh", "sessions")
        H.save("own1", {"cwd": "/elsewhere"}, [{"role": "user", "content": "別の場所の作業"}, {"role": "assistant", "content": "はい"}])
        def run(answers, cwd="/work/proj"):
            it = iter(answers); out = io.StringIO()
            r = H.pick_session(cwd, read=lambda prompt: next(it), out=out)
            return r, out.getvalue()
        r, shown = run(["2"])                                    # this directory: Claude Code and Codex (Antigravity too: cwd /work/proj)
        assert r is not None and "別の場所" not in shown and "Claude" in shown and "Codex" in shown and "Antigravity" in shown
        r, shown = run(["a", "h", "1"])                          # all directories, only housho-code sessions
        assert r.source == "housho" and "別の場所" in shown and "Claude      " not in shown.split("すべてのディレクトリ / housho")[-1]
        r, _ = run(["a", "g", "1"]); assert r.source == "antigravity" and r.title == "ログを調べて"
        r, _ = run(["a", "/README", "1"]); assert r.source == "codex"
        r, _ = run(["q"]); assert r is None
        full = S.load(r.path) if r else None
        r, _ = run(["a", "x", "1"]); assert S.load(r.path).messages                           # a peeked session loads in full


import io


def _mk(n, src="claude"):
    return [S.Session(src, f"id{i:06d}", f"/p/{i}", f"/w/{i % 3}", f"タイトル{i}", 1000.0 + i, last=f"直近の依頼{i}はこれです") for i in range(n)]


def test_arrow_picker():
    pools = {False: _mk(30), True: _mk(30) + _mk(5, "codex")}
    pk = H.Picker("/w/0", loader=lambda all_dirs: pools[all_dirs])
    assert len(pk.items) == 30 and pk.cur == 0
    for k in ("down", "down", "j", "up"): pk.key(k)
    assert pk.cur == 2
    pk.key("pgdn", 10); assert pk.cur == 12
    pk.key("end"); assert pk.cur == 29
    pk.key("down"); assert pk.cur == 29                     # no wrap past the end
    pk.key("home"); pk.key("pgup"); assert pk.cur == 0
    lines = pk.render(5, 100)
    assert "▶" in lines[1] and "\033[7m" in lines[1] and len(lines) == 1 + 5 * 2 + 1 and "Esc 中止" in lines[-1]
    assert "id0000" not in "".join(lines)                    # no ids on screen
    pk.key("end"); lines = pk.render(5, 100)                # the window follows the cursor
    assert "▶" in lines[-3] and "タイトル29" in lines[-3]
    pk.key("a"); assert pk.all_dirs and len(pk.items) == 35
    pk.key("x"); assert len(pk.items) == 5 and all(s.source == "codex" for s in pk.items)
    pk.key("x"); assert len(pk.items) == 35                 # again: all agents
    pk.key("/"); assert pk.typing
    for ch in "タイトル7": pk.key(ch)
    pk.key("backspace"); pk.key("7"); pk.key("enter")
    assert not pk.typing and pk.words == "タイトル7" and [s.title for s in pk.items] == ["タイトル7"]
    pk.key("enter"); assert pk.done and pk.result.title == "タイトル7"
    pk2 = H.Picker("/w/0", loader=lambda a: pools[a]); pk2.key("esc"); assert pk2.done and pk2.result is None
    pk3 = H.Picker("/w/0", loader=lambda a: []); pk3.key("enter"); assert not pk3.done                  # nothing to take over
    assert "該当するセッションはありません" in "".join(pk3.render(5, 80))


def test_read_key_from_pty():
    import pty
    import tty
    m, s = pty.openpty()
    tty.setcbreak(s)                                          # as the picker does: keys arrive without Enter
    for raw, want in ((b"\x1b[A", "up"), (b"\x1b[B", "down"), (b"\x1b[5~", "pgup"), (b"\x1b[6~", "pgdn"), (b"\x1b[H", "home"), (b"\x1bOF", "end"),
                      (b"\r", "enter"), (b"\x7f", "backspace"), (b"a", "a"), ("日".encode(), "日"), (b"\x1b", "esc")):
        os.write(m, raw)
        assert H.read_key(s) == want, raw
    os.close(m); os.close(s)


def test_warm_prefix_and_warmup():
    m = lambda r, c, **k: dict({"role": r, "content": c}, **k)
    assert H.warm_prefix([m("user", "a"), m("assistant", "b"), m("user", "c")]) == [m("user", "a"), m("assistant", "b")]
    assert H.warm_prefix([m("user", "a"), m("assistant", "", tool_calls=[{"id": "1"}]), m("tool", "x")]) == []
    assert H.warm_prefix([m("user", "a"), m("assistant", "b"), m("user", "c"), m("assistant", "", tool_calls=[{"id": "1"}]), m("tool", "x")]) == [m("user", "a"), m("assistant", "b")]
    seen = []
    H.chat = lambda url, body, timeout=600: (seen.append(body), {"warm": "already", "context_tokens": 4321})[1]
    class A: url = "x"; no_status = True; cwd = "/w"; no_escalate = False; max_tokens = 10; reasoning = "low"
    import io, contextlib
    ui = H.UI("text", True, color=False)
    err = io.StringIO()
    msgs = [m("user", "a"), m("assistant", "b")]
    with contextlib.redirect_stderr(err):
        w = H.Warmup(A, "sid9", msgs, {}, ui).start(); w.wait()
    assert seen[0]["warm"] is True and seen[0]["session_id"] == "sid9" and seen[0]["messages"][-1] == m("assistant", "b") and "already in server memory" in err.getvalue()
    # the body the real request will send must begin with exactly the same messages and the same tools / reasoning
    real = H.build_body(A, "sid9", msgs + [m("user", "next")], {})
    assert real["messages"][:len(seen[0]["messages"])] == seen[0]["messages"] and real["tools"] == seen[0]["tools"] and real["reasoning_effort"] == seen[0]["reasoning_effort"]
    assert H.Warmup(A, "s", [m("user", "a")], {}, ui).start().th is None                      # nothing to warm


def test_task_runs_subagents_in_parallel():
    import threading, json as J
    lock, seen, active, peak = threading.Lock(), [], [0], [0]
    def fake_chat(url, body, timeout=600):
        with lock:
            seen.append(body)
        sub = "You are a sub-agent" in body["messages"][0]["content"]
        names = [x["function"]["name"] for x in body["tools"]]
        if not sub and body["messages"][-1]["role"] == "user":
            calls = [{"id": f"c{i}", "type": "function", "function": {"name": "task", "arguments": J.dumps({"description": f"part {i}", "prompt": f"look at part {i}"})}} for i in (1, 2)]
            return {"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": calls}}]}
        if sub:
            assert "task" not in names and "escalate" not in names
            with lock:
                active[0] += 1; peak[0] = max(peak[0], active[0])
            time.sleep(0.3)
            with lock:
                active[0] -= 1
            return {"choices": [{"message": {"role": "assistant", "content": "report: " + body["messages"][1]["content"]}}]}
        return {"choices": [{"message": {"role": "assistant", "content": "all done"}}]}
    H.chat = fake_chat
    import types
    A = types.SimpleNamespace(url="x", no_status=True, no_stream=True, cwd="/tmp", no_escalate=False, no_task=False, max_tokens=10, reasoning="low", max_turns=5, ctx_limit=10**6)
    msgs = [{"role": "user", "content": "do both"}]
    import contextlib, io
    with contextlib.redirect_stderr(io.StringIO()):
        out = H.run_turn(A, "parent", msgs, H.Tools("/tmp", {}), H.Permissions("bypassPermissions", [], False), {}, H.UI("text", False, color=False), {})
    tool_msgs = [m for m in msgs if m["role"] == "tool"]
    assert out == "all done" and [m["content"] for m in tool_msgs] == ["report: look at part 1", "report: look at part 2"]
    assert peak[0] == 2                                   # they ran at the same time
    assert not os.path.exists(H._own_path("parent-sub1"))  # sub-agents leave no session file


def test_resume_flow(monkeypatch=None):
    with tempfile.TemporaryDirectory() as tmp:
        make_home(tmp)
        os.environ["HOUSHO_HOME"] = os.path.join(tmp, "hh"); H.SESS_DIR = os.path.join(tmp, "hh", "sessions")
        seen = []
        H.chat = lambda url, body, timeout=600: (seen.append(body), {"choices": [{"message": {"role": "assistant", "content": "了解"}}]})[1]
        assert H.main(["-r", "codex:bbbb2222", "-p", "続けて", "--cwd", tmp, "--url", "x", "--no-stream"]) == 0
        msgs = seen[0]["messages"]
        assert msgs[0]["role"] == "system" and msgs[1]["content"].startswith("[context]") and "別のエージェント(codex)" in msgs[3]["content"] and msgs[-1]["content"] == "続けて"
        sid = seen[0]["session_id"]
        assert H.main(["-c", "-p", "もう一回", "--cwd", tmp, "--url", "x", "--no-stream"]) == 0
        assert seen[1]["session_id"] == sid and len(seen[1]["messages"]) > len(msgs)                  # -c continues our own copy
        assert H.main(["-r", sid[:6], "-p", "また", "--cwd", tmp, "--url", "x", "--no-stream"]) == 0 and seen[2]["session_id"] == sid
        assert H.main(["-r", "nonexistent-id", "-p", "x", "--cwd", tmp, "--url", "x", "--no-stream"]) == 1


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("ok", n)


def test_skills():
    import importlib.util, os, tempfile
    spec = importlib.util.spec_from_file_location("hc", "cli/housho_code.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    d = tempfile.mkdtemp(); os.makedirs(os.path.join(d, "demo-skill"))
    open(os.path.join(d, "demo-skill", "SKILL.md"), "w").write(
        "---\nname: demo-skill\ndescription: Demo skill for tests.\n---\n\n# Demo\nFollow these steps.\n")
    open(os.path.join(d, "demo-skill", "notes.md"), "w").write("extra")
    sk = m.load_skills([d])
    assert sk["demo-skill"][1].startswith("Demo skill")
    out = m.Tools("/tmp", sk).run("skill", {"name": "DEMO-SKILL"})
    assert out.startswith("# Demo") and "notes.md" in out
    assert "demo-skill" in m.skills_index(sk)
    assert m.Permissions("plan", [], False).check("skill", {})[0]
