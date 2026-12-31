#!/usr/bin/env python3
"""Unit tests for exact-allowlist tool name normalization, Permissions non-bypass,
and audit logging of raw malformed tool names in cli/housho_code.py."""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "cli"))
import housho_code as hc  # noqa: E402


def main():
    failed = 0

    def check(ok: bool, msg: str):
        nonlocal failed
        print(f"  [{'PASS' if ok else 'FAIL'}] {msg}")
        if not ok:
            failed += 1

    cases = [
        ("bash", "bash"),
        ("bash.bash", "bash"),
        ("t_bash", "bash"),
        ("t_bash.bash", "bash"),
        ("t_bash.t_bash", "bash"),
        ("functions.bash", "bash"),
        ("default_api:read", "read"),
        ("tools/grep", "grep"),
        ("tools.t_write", "write"),
        ("  `BASH()` ", "bash"),
        ("functions.task", "task"),
        ("skill.skill", "skill"),
        # Unknown, ambiguous, or non-allowlisted namespaces must NOT be remapped
        ("unknown_tool", "unknown_tool"),
        ("bash.read", "bash.read"),
        ("evil.bash", "evil.bash"),
        ("assistant.edit", "assistant.edit"),
        ("t_unknown", "t_unknown"),
        ("bash.bash.bash", "bash.bash.bash"),
    ]
    for raw, want in cases:
        got = hc.normalize_tool_name(raw)
        check(got == want, f"normalize_tool_name({raw!r}) == {want!r} (got {got!r})")

    # Future real tool starting with 't_' MUST match known verbatim and NEVER be stripped to 'foo'
    future_known = frozenset({"foo", "t_foo"})
    check(hc.normalize_tool_name("t_foo", known=future_known) == "t_foo",
          "future real tool 't_foo' in known set is preserved verbatim (never stripped to 'foo')")

    with tempfile.TemporaryDirectory() as td:
        old_home = os.environ.get("HOUSHO_HOME")
        os.environ["HOUSHO_HOME"] = td
        try:
            # parse_calls normalizes before dispatch AND logs raw names to audit JSONL (not msgs)
            msg = {
                "tool_calls": [
                    {"id": "c0", "function": {"name": "bash", "arguments": '{"command":"pwd"}'}},
                    {"id": "c1", "function": {"name": "t_bash.bash", "arguments": '{"command":"echo hi"}'}},
                    {"id": "c2", "function": {"name": "default_api:read", "arguments": '{"path":"a.txt"}'}},
                ]
            }
            parsed = hc.parse_calls(msg, session_id="sess-audit-1")
            check([c["name"] for c in parsed] == ["bash", "bash", "read"],
                  "parse_calls normalizes malformed tool names cleanly")

            log_path = os.path.join(td, "tool_name_rewrites.jsonl")
            check(os.path.isfile(log_path), "audit log tool_name_rewrites.jsonl created on rewrite")
            rows = [json.loads(l) for l in open(log_path, encoding="utf-8") if l.strip()]
            check(len(rows) == 2 and rows[0]["raw"] == "t_bash.bash" and rows[0]["canonical"] == "bash" and
                  rows[0]["session_id"] == "sess-audit-1" and rows[1]["raw"] == "default_api:read" and
                  rows[1]["canonical"] == "read",
                  "audit log records exact raw->canonical distribution & session_id (normal 'bash' emits 0 records)")

            # Permissions.check() MUST normalize directly (even if caller bypasses parse_calls) so aliases cannot evade denial
            p_plan = hc.Permissions("plan", [], interactive=False)
            ok_b1, _ = p_plan.check("t_bash.bash", {"command": "rm -rf /"})
            ok_w1, _ = p_plan.check("functions.write", {"path": "x.txt", "content": "x"})
            ok_r1, _ = p_plan.check("default_api:read", {"path": "a.txt"})
            check((not ok_b1) and (not ok_w1) and ok_r1,
                  "Permissions.check() denies raw 't_bash.bash' & 'functions.write' in plan mode and allows 'default_api:read'")

            p_edits = hc.Permissions("acceptEdits", [], interactive=False)
            ok_b2, _ = p_edits.check("bash.bash", {"command": "id"})
            ok_w2, _ = p_edits.check("t_write", {"path": "x.txt", "content": "x"})
            check((not ok_b2) and ok_w2,
                  "Permissions.check() denies 'bash.bash' and allows 't_write' in acceptEdits mode")

            # Allowed-list rule side also normalizes symmetrically without permitting forbidden commands
            p_allow = hc.Permissions("default", ["bash(git status:*)"], interactive=False)
            ok_allow_good, _ = p_allow.check("t_bash.bash", {"command": "git status -s"})
            ok_allow_bad, _ = p_allow.check("t_bash.bash", {"command": "rm -rf /tmp/x"})
            ok_allow_alias_rule, _ = hc.Permissions("default", ["t_bash(git status:*)"], interactive=False).check("bash", {"command": "git status"})
            check(ok_allow_good and (not ok_allow_bad) and ok_allow_alias_rule,
                  "Permissions allowedTools normalizes both call & rule symmetrically while blocking disallowed commands")

            # Tools.run executes normalized tool, logs rewrite, and never leaks internal 't_' AttributeError
            t = hc.Tools(td)
            out = t.run("t_bash.bash", {"command": "echo normalized-ok"}, session_id="sess-audit-2")
            check("normalized-ok" in out and "[exit 0]" in out, "Tools.run('t_bash.bash', ...) executes bash cleanly")
            rows2 = [json.loads(l) for l in open(log_path, encoding="utf-8") if l.strip()]
            check(len(rows2) == 3 and rows2[2]["source"] == "tools.run" and rows2[2]["raw"] == "t_bash.bash",
                  "direct Tools.run rewrite is also recorded in tool_name_rewrites.jsonl")
            err = t.run("bogus_tool", {})
            check("unknown tool" in err and "t_bogus" not in err and "AttributeError" not in err,
                  "Tools.run('bogus_tool', ...) returns clean error without leaking internal 't_' AttributeError")
        finally:
            if old_home is None:
                os.environ.pop("HOUSHO_HOME", None)
            else:
                os.environ["HOUSHO_HOME"] = old_home

    print(f"FAILED ({failed})" if failed else "ALL TOOL NORMALIZE TESTS PASSED")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
