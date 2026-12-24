#!/usr/bin/env python3
"""Reference model of tool single-flight (scripts/tool_dedup_census.py: readonly_class, DedupPolicy). CPU, no model.
The model is what the census replays over the logs; it is NOT wired into the runtime (docs/tool-dedup-study.md).
  python3 tests/tool_dedup_policy_test.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
from tool_dedup_census import DedupPolicy, readonly_class  # noqa: E402

RO = [
    "pwd", "ls -la", "ls -la /app && cat /app/a.txt | head -20", "cat a.txt 2>/dev/null | wc -l", 'grep -rn "foo$" src | head',
    "grep -n 'a|b' x.c; echo ---; tail -n 5 x.c", "stat -c '%s %Y' -- '/app/x y.c' 2>/dev/null", "test -f '/app/x.c' && head -c 4000000 -- '/app/x.c'",
    "cd '/app' && find . \\( -name .git -o -name __pycache__ \\) -prune -o -type f -print 2>/dev/null | head -n 300 | sed 's|^\\./||' | sort",
    "sed -n '10,20p' file.c", 'find / -name "*.h" 2>/dev/null | sort | uniq', "python3 --version", "git log --oneline -5", "cd src && ls", "echo $HOME",
    "which gcc || echo none", "ls -la;",
]
SE = [
    "cat a.txt > b.txt", "echo hi >> log", "rm -f a", "python3 -c 'print(1)'", "python3 script.py --version", "./tool --version", "ls $(pwd)", "ls `pwd`", "FOO=1 ls",
    "sed -i 's/a/b/' f", "sed 's/a/b/w out' f", "sed -n '1,5p;w x' f", "find . -name x -delete", "find . -exec rm {} \\;", "sort -o out in", "tail -f log",
    "cat /proc/meminfo", "date", "ps aux", "make", "ls &", "cat <<EOF", "cat < in", "echo $RANDOM", "echo ${X:=1}", "git status", "git diff", "curl http://x",
    "awk '{print $1}' f", "xargs ls", "ls | tee out", "env X=1 ls", "sleep 5", "(ls)", "ls 2> err.txt", "head -n 5 f | python3", "command ls", "hostname newname",
    "pip install x", "", "cat 'unterminated", "ls \\", "ls\x00", "x" * 5000,
]
fail = 0


def check(ok, what):
    global fail
    print("  [%s] %s" % ("PASS" if ok else "FAIL", what))
    fail += not ok


check(all(readonly_class(c) == "ro" for c in RO), "%d read-only forms are on the allowlist" % len(RO))
bad = [c for c in SE if readonly_class(c) != "se"]
check(not bad, "%d side-effecting, volatile or unparsable forms are not (%s)" % (len(SE), bad[:3]))

P = DedupPolicy(ttl=30)
A = ("box1", "scopeA", "/app", "env0")
check(P.call(*A, "cat f", 0.0, 0.1, "v1") == ("exec", "v1"), "first read executes")
check(P.call(*A, "cat f", 1.0, 0.1, "XX") == ("hit", "v1"), "the same read in the same scope is served from the cache")
check(P.call("box1", "scopeA", "/app/sub", "env0", "cat f", 2.0, 0.1, "v2") == ("exec", "v2"), "same string, different working directory: executes")
check(P.call("box2", "scopeA", "/app", "env0", "cat f", 3.0, 0.1, "v3") == ("exec", "v3"), "same string, different sandbox: executes")
check(P.call("box1", "scopeB", "/app", "env0", "cat f", 4.0, 0.1, "v4") == ("exec", "v4"), "same string, different permission scope: executes")
check(P.call("box1", "scopeA", "/app", "env1", "cat f", 5.0, 0.1, "v5") == ("exec", "v5"), "same string, different environment: executes")
check(P.call(*A, "cat f", 6.0, 0.1, "XX") == ("hit", "v1"), "the first scope still has its own entry")
check(P.call(*A, "echo x > f", 7.0, 0.1, "w")[0] == "exec", "a write executes")
check(P.call(*A, "cat f", 8.0, 0.1, "v6") == ("exec", "v6"), "a read after a write in the sandbox executes again (generation)")
check(P.call("box2", "scopeA", "/app", "env0", "cat f", 8.5, 0.1, "XX") == ("hit", "v3"), "a write in another sandbox does not invalidate this one")
for i in range(3):
    r = P.call(*A, "make test", 9.0 + i, 0.1, "m%d" % i)
    check(r == ("exec", "m%d" % i), "a command that is not on the allowlist is never cached (call %d)" % (i + 1))
check(P.call(*A, "cat f", 13.0, 0.1, "v7") == ("exec", "v7"), "and it invalidated the reads before it")
check(P.call(*A, "cat f", 50.0, 0.1, "v8") == ("exec", "v8"), "an entry older than the TTL is not used")
check(P.call(*A, "ls", 60.0, 2.0, "l1") == ("exec", "l1") and P.call(*A, "ls", 61.0, 2.0, "XX") == ("coalesced", "l1"), "an identical read that starts while the first is running joins it")
Q = DedupPolicy(ttl=30)
Q.call(*A, "ls", 0.0, 5.0, "l1")
Q.call(*A, "touch x", 1.0, 0.1, "")
check(Q.call(*A, "ls", 2.0, 5.0, "l2") == ("exec", "l2"), "a write that starts while a read is running: a later identical read does not join it")
check(Q.call("box1", "scopeB", "/app", "env0", "ls", 2.5, 5.0, "l3") == ("exec", "l3"), "a running read is not joined from another permission scope")
check(P.stats["hits"] == 3 and P.stats["coalesced"] == 1 and P.stats["invalidations"] == 4, "counters: hits, coalesced, invalidations")
print("TOOL_DEDUP_POLICY FAILED (%d)" % fail if fail else "TOOL_DEDUP_POLICY OK")
sys.exit(1 if fail else 0)
