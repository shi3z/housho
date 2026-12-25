#!/usr/bin/env python3
"""Test-time scaling arms (benchmarks/harness/housho_tts.py) without a model and without Docker.

    python3 tests/tts_test.py [output.json]

A scripted server speaks the session protocol of housho-serve (sessions, next / result, ledger); what a session "does"
is a small generator per role (attempt, verifier, solver, judge, finalize) that asks for shell commands and reads their
output. The sandboxes are directory copies with the interface of branch_sandbox.Sandboxes, so every command really
runs, in the copy it was routed to. Nothing here says anything about a model; what is shown is the orchestration:

  off        without `tts` the adapter sends the options it sent before and never loads the module
  isolation  attempts do not see each other's files; the environment is untouched until the merge; it then holds the
             chosen attempt's files and nothing of the others
  selection  verifier verdicts and cross-run check suites choose the right candidate against a wrong majority; the
             cheap rule (select=self) follows the majority; a verifier that says PASS against its own suite is caught;
             a verifier with an empty suite is outvoted by the cross checks; ties go to a judge, an unreadable judge to the rank
  budgets    generated tokens (grants can never be overdrawn together), wall clock, GPU seconds; nothing starts without budget
  C          failures found by the verifier reach the next solver; rounds are bounded
  D          a stalled attempt is stopped, the next one starts from the untouched environment and is told what failed
  F, H       shared levels: the scout's report is every attempt's first level (F); a lead's plan is its group's second
             level (H); the first session of a level goes alone, its siblings start from its snapshot; a scout or lead
             without a report degrades to less sharing, never to a stop; with verification, a retry that is told the
             arm's own verifier's failures works in a copy of the chosen candidate
  accounting sums over sessions equal the server's own ledger, and two runs give the same numbers

Exit status: number of failed checks."""
import asyncio, difflib, filecmp, json, os, shutil, subprocess, sys, tempfile, threading, time, types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "benchmarks", "harness"))
import housho_tts
from housho_tts import Budget, Tts, changes_of, parse_choice, parse_verdict, rank, signature

results, fails = [], []
def check(ok, what, detail=""):
    print(("PASS " if ok else "FAIL ") + what + (f"  [{detail}]" if detail and not ok else ""), flush=True)
    results.append({"check": what, "ok": bool(ok), "detail": str(detail)[:300]})
    if not ok: fails.append(what)

# ---- the scripted server ---------------------------------------------------------------------------------------------

SYS, STEP_TOK = 1000, 100
class Session:
    def __init__(self, sid, o, behave):
        self.sid, self.o, self.behave = sid, o, behave
        self.cv = threading.Condition()
        self.out, self.answers, self.trace = [], {}, []
        self.state, self.status, self.text, self.cancel = "running", "", "", False
        self.gen = self.turns = self.calls = self.stalls = 0
        self.gpu = 0.0
        self.t0 = time.time()
        threading.Thread(target=self.run, daemon=True).start()
    def spend(self, n):
        tb = int(self.o.get("token_budget", 0) or 0)
        if tb and self.gen + n > tb: return False
        self.gen += n; self.gpu += n / 400.0; self.turns += 1
        return True
    def run(self):
        out, first = None, True
        try:
            g = self.behave(self.o)
            while True:
                step = next(g) if first else g.send(out)
                out, first = "", False
                tbs = float(self.o.get("time_budget_s", 0) or 0)
                if self.cancel: self.status = "cancelled"; break
                if tbs and time.time() - self.t0 > tbs: self.status = "budget"; break
                kind = step[0]
                if kind in ("exec", "gen", "stall", "done") and not self.spend(step[2] if len(step) > 2 else STEP_TOK): self.status = "budget"; break
                if kind == "exec":
                    with self.cv:
                        cid = len(self.answers) + len(self.out) + 1
                        self.out.append({"type": "exec", "call_id": cid, "command": step[1], "timeout_s": 30}); self.calls += 1
                        self.cv.notify_all()
                        self.cv.wait_for(lambda: cid in self.answers or self.cancel, timeout=60)
                        a = self.answers.get(cid)
                    if a is None: self.status = "cancelled"; break
                    out = a["output"]
                    self.trace.append({"t": time.time() - self.t0, "dur_s": 0, "command": step[1], "exit_code": a["exit_code"], "output_head": out[:2000]})
                elif kind == "stall": self.stalls += 1
                elif kind == "sleep":
                    end = time.time() + step[1]
                    while time.time() < end and not self.cancel and not (tbs and time.time() - self.t0 > tbs): time.sleep(0.05)
                    if time.time() < end: self.status = "cancelled" if self.cancel else "budget"; break
                elif kind == "done": self.text = step[1]; self.status = "done"; break
                out = out or " "
        except StopIteration:
            self.status = self.status or "done"
        except Exception as e:                                   # a mistake in a scripted role must not hang the test
            self.status = f"error: {type(e).__name__}: {e}"
        with self.cv:
            self.state = "done"; self.cv.notify_all()
    def prompt(self, first):
        # the stub's model of snapshot reuse: a session starts from the longest boundary an EARLIER session declared that is
        # a prefix of its own levels (system prompt; + request; + each shared note). parked: set by the stub at creation.
        task, note = len(self.o["instruction"]) // 4, len(self.o.get("attempt_note", "")) // 4
        lv = [len(x) // 4 for x in self.o.get("shared_notes", [])]
        cached = 0 if first else SYS + (task + sum(lv[:self.parked - 1]) if self.parked else 0)
        return SYS + task + sum(lv) + note - cached, cached
    def result(self):
        return {"status": self.status, "final_text": self.text, "generated_tokens": self.gen, "turns": self.turns, "tool_calls": self.calls, "errors": []}

class Stub:
    def __init__(self, behave):
        self.behave, self.sessions, self.order, self.lock, self.old_server, self.parked, self.features = behave, {}, [], threading.Lock(), False, set(), ["attempt_note", "task_snapshot", "shared_notes"]
        stub = self
        class H(BaseHTTPRequestHandler):
            def log_message(self, *a): pass
            def _send(self, o, code=200):
                b = json.dumps(o).encode(); self.send_response(code); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
            def _body(self): return json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0)) or 0) or b"{}")
            def do_POST(self):
                b = self._body(); p = self.path.split("/")
                if self.path == "/v1/sessions":
                    with stub.lock:
                        sid = f"s{len(stub.order) + 1}"; stub.order.append(sid)
                        key = (b["instruction"], *b.get("shared_notes", []))
                        parked = max((n for n in range(1, len(key) + 1) if key[:n] in stub.parked), default=0)      # levels found parked: request, + notes
                        if b.get("task_snapshot"): stub.parked.add(key)
                        seen = {x.o.get("tts_role"): x.gen for x in stub.sessions.values()}       # what the others had generated when this one was opened
                        stub.sessions[sid] = Session(sid, b, stub.behave); stub.sessions[sid].parked = parked; stub.sessions[sid].gen_at_open = seen
                    return self._send({"id": sid})
                s = stub.sessions[p[3]]
                with s.cv: s.answers[b["call_id"]] = b; s.cv.notify_all()
                self._send({})
            def do_DELETE(self):
                s = stub.sessions.get(self.path.split("/")[3])
                if s:
                    with s.cv: s.cancel = True; s.cv.notify_all()
                    with s.cv: s.cv.wait_for(lambda: s.state == "done", timeout=10)
                self._send({})
            def do_GET(self):
                p = self.path.split("?")[0].split("/")
                if p[2] == "ledger":
                    s = stub.sessions.get(p[3])
                    return self._send(stub.ledger(s)) if s else self._send({"error": "none"}, 404)
                if p[2] == "stats": return self._send({"default_context_budget": 48000, **({} if stub.old_server else {"session_features": stub.features})})
                s = stub.sessions[p[3]]
                if len(p) > 4 and p[4] == "next":
                    wait = int(self.path.split("wait=")[1]) if "wait=" in self.path else 1
                    with s.cv:
                        s.cv.wait_for(lambda: s.out or s.state == "done", timeout=min(wait, 2))
                        if s.out: return self._send(s.out.pop(0))
                        if s.state == "done": return self._send({"type": "done", "result": s.result()})
                    return self._send({"type": "idle"})
                self._send({"id": s.sid, "state": s.state, "result": s.result(), "trace": s.trace})
        self.http = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.base = f"http://127.0.0.1:{self.http.server_address[1]}"
        threading.Thread(target=self.http.serve_forever, daemon=True).start()
    def ledger(self, s):
        pr, cached = s.prompt(self.order[0] == s.sid)
        return {"generated": {"total": s.gen}, "prefill": {"total": pr, "not_evaluated": {"snapshot_cached": cached}}, "gpu": {"gpu_row_share_s": s.gpu, "gpu_step_s": s.gpu, "rows": s.gen + pr},
                "counters_through": {"turns": s.turns, "tool_calls": s.calls}, "branches": [{"counters": {"stalls": s.stalls, "stall_appends": 0}}]}
    def by_role(self): return {s.o.get("tts_role", "?"): s for s in self.sessions.values()}
    def close(self): self.http.shutdown()

# ---- sandboxes as directory copies -----------------------------------------------------------------------------------

class DirSandboxes:
    """The interface of branch_sandbox.Sandboxes over plain directories: the 'environment' is a directory, a sandbox a
    copy of it. Commands run with bash in the copy (relative paths). Enough to show where the orchestration runs what."""
    WD = "/app"
    def __init__(self, env, live=()):
        self.env, self.root, self.live, self.ids, self.log = env, tempfile.mkdtemp(prefix="tts_sbx_"), list(live), set(), []
    def _d(self, k): return os.path.join(self.root, str(int(k)))
    def live_state(self): return self.live
    def create(self, k, base=None):
        shutil.copytree(self.env if base is None else self._d(base), self._d(k), symlinks=True); self.ids.add(int(k)); self.log.append(("create", int(k), base))
    def exec(self, k, command, cwd=None, timeout=120):
        if int(k) not in self.ids: raise RuntimeError("no such sandbox")
        r = subprocess.run(["bash", "-c", command], cwd=self._d(k), capture_output=True, text=True, timeout=timeout)
        return r.returncode, r.stdout + r.stderr
    def ps(self, k): return [{"cmdline": "server --port 1"}] if os.path.exists(os.path.join(self._d(k), "SERVICE")) else []
    def diff(self, k):
        changes, patch = [], []
        def walk(c):
            for n in sorted(c.left_only): changes.append({"path": f"{self.WD}/{os.path.relpath(os.path.join(c.left, n), self.env)}", "change": "deleted", "kind": "deleted"})
            for n in sorted(c.right_only + c.diff_files):
                p = os.path.join(c.right, n); rel = os.path.relpath(p, self._d(k))
                if os.path.isdir(p):
                    for r, _, fs in os.walk(p):
                        for f in sorted(fs): changes.append({"path": f"{self.WD}/{os.path.relpath(os.path.join(r, f), self._d(k))}", "change": "added", "kind": "file", "bytes": os.path.getsize(os.path.join(r, f)), "in_patch": False})
                    continue
                old = open(os.path.join(c.left, n)).read().splitlines(True) if n in c.diff_files else []
                d = "".join(difflib.unified_diff(old, open(p).read().splitlines(True), "a/app/" + rel, "b/app/" + rel))
                changes.append({"path": f"{self.WD}/{rel}", "change": "modified" if n in c.diff_files else "added", "kind": "file", "bytes": os.path.getsize(p), "in_patch": True}); patch.append(d)
            for sub in c.subdirs.values(): walk(sub)
        walk(filecmp.dircmp(self.env, self._d(k)))
        return {"changes": changes, "patch": "".join(patch)}
    def adopt(self, k):
        self.log.append(("adopt", int(k), sorted(os.listdir(self.env))))            # what the environment held just before the merge
        shutil.rmtree(self.env); shutil.copytree(self._d(k), self.env, symlinks=True)
    def drop(self, k): shutil.rmtree(self._d(k), ignore_errors=True); self.ids.discard(int(k)); self.log.append(("drop", int(k), None))
    def close(self):
        for k in list(self.ids): self.drop(k)
        shutil.rmtree(self.root, ignore_errors=True); self.log.append(("close", 0, None))

def environment():
    d = tempfile.mkdtemp(prefix="tts_env_")
    open(os.path.join(d, "question.txt"), "w").write("What is 6 x 7? Write the number into answer.txt.\n")
    async def execute(command, timeout_s):
        r = await asyncio.to_thread(lambda: subprocess.run(["bash", "-c", command], cwd=d, capture_output=True, text=True, timeout=timeout_s))
        return r.returncode, r.stdout + r.stderr
    return d, execute

TASK = "Read question.txt and write the answer, a single number, into answer.txt in the working directory."
OPTS = dict(agents=1, memory_tools=True, stall_turns=12, max_turns=500, token_budget=0, context_budget=48000, task_id="t", trial_id="t__x", condition="D")
CK = ".tts_checks"

def run(behave, cfg, live=(), sandboxes=True, opts=OPTS):
    """One trial. Returns (record, result, environment directory, sandboxes, stub)."""
    stub = Stub(behave); env, execute = environment(); box = {}
    async def make():
        box["sb"] = DirSandboxes(env, live); return box["sb"]
    t = Tts(stub.base, TASK, execute, "/app", opts, dict(dict(poll_s=1, check_dir=CK, seed=11, min_attempt_s=1), **cfg), make_sandboxes=make if sandboxes else None)
    res, trace, rec = asyncio.run(t.run())
    stub.close()
    return rec, res, env, box.get("sb"), stub

def read(env, name):
    try: return open(os.path.join(env, name)).read().strip()
    except OSError: return None

# what the scripted roles do -------------------------------------------------------------------------------------------

def attempt_writes(answers, marker=True):
    """attempt n writes answers[n] into answer.txt (and a marker of its own in a cache directory, which the selection ignores)."""
    def g(o):
        n = int(o.get("tts_role", "attempt1").replace("attempt", "").replace("solver", ""))
        out = yield ("exec", f"ls; mkdir -p __pycache__; echo {n} > __pycache__/m_{n}; echo {answers[n]} > answer.txt" if marker else f"echo {answers[n]} > answer.txt")
        yield ("done", f"attempt {n} wrote {answers[n]}; saw: {' '.join(out.split())}")
    return g

def verifier_honest(o):
    out = yield ("exec", f"mkdir -p {CK} && printf '#!/bin/bash\\ngrep -qx 42 answer.txt\\n' > {CK}/run.sh && chmod +x {CK}/run.sh; bash {CK}/run.sh; echo rc=$?; cat answer.txt")
    if "rc=0" in out: yield ("done", "Checked.\nVERDICT: PASS\nFAILURES:\n- none")
    else: yield ("done", f"Checked.\nVERDICT: FAIL\nFAILURES:\n- answer.txt holds {out.split()[-1]}, but 6 x 7 is 42 (cat answer.txt)")

def roles(**by):
    def behave(o):
        r = "".join(ch for ch in o.get("tts_role", "attempt") if not ch.isdigit())
        return by[r](o)
    return behave

# ---- units -----------------------------------------------------------------------------------------------------------

check(parse_verdict("x\nVERDICT: FAIL\nFAILURES:\n- a is wrong\n- b missing\n") == ("FAIL", ["a is wrong", "b missing"]), "verdict: FAIL with its failure lines")
check(parse_verdict("VERDICT: FAIL (first try)\n...\nVERDICT: PASS\nFAILURES:\n- none")[0] == "PASS", "verdict: only the last verdict line counts")
check(parse_verdict("I think it passes.")[0] == "unknown" and parse_verdict("")[0] == "unknown", "verdict: no verdict line is unknown, never PASS")
check(parse_verdict("VERDICT: PASS\nFAILURES:\n- output file missing")[0] == "unknown", "verdict: PASS with listed failures is unknown")
check(parse_verdict("The VERDICT: PASS is likely")[0] == "unknown", "verdict: must be a line of its own")
check(parse_choice("...\nCHOICE: 2\n", 3) == 2 and parse_choice("CHOICE: 7", 3) is None and parse_choice("choice two", 3) is None, "judge: a choice outside the candidates is no choice")
b = Budget(tokens=1000)
g1, g2, g3 = b.grant(600), b.grant(600), b.grant(600)
check((g1, g2, g3) == (600, 400, 0), "budget: grants never add up to more than the budget", (g1, g2, g3))
b.settle(g1, 250); check(b.tokens_left() == 350 and b.grant() == 350, "budget: unused tokens of an ended session return")
check(Budget(wall_s=10).grant(500) == 500 and Budget(wall_s=10).grant() is None, "budget: without a token budget a session gets its own bound or none")
ch = changes_of({"changes": [{"path": "/tmp/x", "change": "added"}, {"path": "/app/__pycache__/a.pyc", "change": "added"}, {"path": "/etc/hosts2", "change": "added"}, {"path": "/app/a.txt", "change": "added"}]}, "/app")
check([c["path"] for c in ch] == ["/app/a.txt", "/etc/hosts2"], "candidates: temporary files and caches are not changes; the working directory comes first")
c1 = [{"path": "/app/a", "change": "added", "kind": "file", "bytes": 3}]
check(signature(c1, "p", {}) == signature(list(c1), "p", {}) and signature(c1, "p", {}) != signature(c1, "q", {}) and signature(c1, "p", {"/app/a": "1"}) != signature(c1, "p", {"/app/a": "2"}),
      "candidates: the signature depends on paths, diffs and content hashes")
mk = lambda n, v, st="done", ag=1, tok=100, cp=0, cf=0: {"n": n, "verdict": v, "status": st, "agreement": ag, "generated_tokens": tok, "cross_pass": cp, "cross_fail": cf}
check([c["n"] for c in rank([mk(1, "FAIL", ag=3), mk(2, "unknown"), mk(3, "PASS", st="timeout")])] == [3, 2, 1], "rank: a verdict outranks agreement and a clean ending")
check([c["n"] for c in rank([mk(1, "PASS", cf=1), mk(2, "PASS", cp=1)])] == [2, 1], "rank: cross checks decide between equal verdicts")
check([c["n"] for c in rank([mk(1, None, ag=2), mk(2, None, ag=1)], use_verdicts=False)] == [1, 2], "rank: without verdicts the majority wins (the cheap rule)")
for bad in (dict(arm="B"), dict(arm="X", wall_s=5), dict(arm="B", wall_s=5, attempt_share=0.9, verify_share=0.2), dict(arm="B", wall_s=5, kk=3), dict(arm="H", wall_s=5, k=3, groups=2),
            dict(arm="F", wall_s=5, scout_share=0.8), dict(arm="H", wall_s=5, retry=1, retry_share=0.2), dict(arm="H", wall_s=5, retry=1, rebut=True, attempt_share=0.6, verify_share=0.18, retry_share=0.15)):
    try: Tts("http://x", TASK, None, "/app", OPTS, bad); ok = False
    except ValueError: ok = True
    check(ok, f"config refused: {bad}")

# ---- off: the adapter without tts -------------------------------------------------------------------------------------

try:
    import harbor.agents.base  # noqa
    real_harbor = True
except Exception:
    real_harbor = False
    for name in ("harbor", "harbor.agents", "harbor.agents.base", "harbor.environments", "harbor.environments.base", "harbor.models", "harbor.models.agent", "harbor.models.agent.context"):
        sys.modules[name] = types.ModuleType(name)
    class BaseAgent:
        def __init__(self, logs_dir, model_name=None, **k): self.logs_dir = logs_dir
    sys.modules["harbor.agents.base"].BaseAgent = BaseAgent
    sys.modules["harbor.environments.base"].BaseEnvironment = object
    sys.modules["harbor.models.agent.context"].AgentContext = object
for m in [m for m in sys.modules if m == "housho_tts"]: del sys.modules[m]
import housho_harbor
class Env:
    def __init__(self, d): self.d = d
    async def exec(self, command, cwd=None, timeout_sec=None, **k):
        r = await asyncio.to_thread(lambda: subprocess.run(["bash", "-c", command], cwd=self.d, capture_output=True, text=True, timeout=timeout_sec or 60))
        return types.SimpleNamespace(stdout=r.stdout, stderr=r.stderr, return_code=r.returncode)
def adapter(tts):
    stub = Stub(roles(attempt=attempt_writes({1: 42})))
    env, _ = environment(); logs = tempfile.mkdtemp(prefix="tts_logs_"); os.makedirs(os.path.join(logs, "agent"))
    ag = housho_harbor.HoushoAgent(os.path.join(logs, "agent"), "m", server=stub.base, mode="D", **({"tts": tts} if tts else {}))
    ctx = types.SimpleNamespace()
    asyncio.run(ag.run(TASK, Env(env), ctx))
    stub.close()
    return stub, env, os.path.join(logs, "agent"), ctx, ag
stub, env, logs, ctx, ag = adapter(None)
o = stub.sessions["s1"].o
want = dict(dict(think_budget=3000), **housho_harbor.MODES["D"], max_turns=500, token_budget=0, context_budget=48000, task_id="tts_logs", workspace=env, instruction=TASK)
extra = set(o) - set(want) - {"trial_id", "condition"}
check("housho_tts" not in sys.modules, "off: the adapter without tts does not load the module")
check(not extra and all(o[k] == v for k, v in want.items() if k not in ("task_id", "workspace")) and len(stub.sessions) == 1, "off: the options sent are exactly the mode's (no seed, note, snapshot or label)", sorted(extra))
check(not os.path.exists(os.path.join(logs, "housho_tts.json")) and read(env, "answer.txt") == "42" and ag.version() == "native-D", "off: no tts record, the session ran in the environment")
stub, env, logs, ctx, ag = adapter(json.dumps({"arm": "A", "wall_s": 30}))
o = stub.sessions["s1"].o
rec = json.load(open(os.path.join(logs, "housho_tts.json")))
check(o.get("task_snapshot") is True and o.get("seed", 0) > 0 and "attempt_note" not in o and o.get("time_budget_s", 0) > 0 and ag.version() == "native-D+ttsA", "on (arm A): seed from the trial's name, snapshot boundary, time budget; no note")
check(rec["schema"] == "housho-tts-1" and rec["totals"]["sessions"] == 1 and ctx.n_output_tokens == rec["totals"]["generated_tokens"] == 200 and read(env, "answer.txt") == "42",
      "on (arm A): one session in the environment, its record written, Harbor's token counts are the record's sums", rec["totals"])
print(f"(harbor: {'installed' if real_harbor else 'stubbed'})")

# ---- B: isolation and selection ---------------------------------------------------------------------------------------

WRONG_MAJ = {1: 41, 2: 42, 3: 41}
rec, res, env, sb, stub = run(roles(attempt=attempt_writes(WRONG_MAJ), verifier=verifier_honest), dict(arm="B", k=3, wall_s=60))
att = {s["n"]: s for s in rec["sessions"] if s["role"] == "attempt"}
texts = {n: stub.by_role()[f"attempt{n}"].text for n in (1, 2, 3)}
check(len(att) == 3 and len({s["sandbox"] for s in att.values()}) == 3 and len({s["seed"] for s in att.values()}) == 3, "B: three attempts, a sandbox and a random stream each")
check(all("m_" not in t and "answer.txt" not in t for t in texts.values()), "B isolation: no attempt saw a file of another attempt (each listed the environment before writing)", texts)
adopt = [l for l in sb.log if l[0] == "adopt"]
check(len(adopt) == 1 and adopt[0][2] == ["question.txt"], "B isolation: the environment was untouched until the merge", adopt)
check(read(env, "answer.txt") == "42" and sorted(os.listdir(os.path.join(env, "__pycache__"))) == ["m_2"] and not os.path.exists(os.path.join(env, CK)),
      "B isolation: after the merge the environment holds the chosen attempt's files, nothing of the others, nothing of a verifier")
sel = rec["selection"]
check(sel["chosen"] == 2 and sel["chosen_verdict"] == "PASS" and sel["reason"] == "rank", "B selection: the verified candidate is chosen against a wrong majority (2 of 3 attempts agreed on 41)", sel["reason"])
cands = {c["n"]: c for c in sel["candidates"]}
check(cands[1]["signature"] == cands[3]["signature"] != cands[2]["signature"] and cands[1]["agreement"] == 2 and rec["totals"]["verification_rounds"] == 2,
      "B selection: identical candidates are one group and are verified once (2 verifiers for 3 attempts)")
check(sel["matrix"] == {"1": {"1": 1, "2": 0}, "2": {"1": 1, "2": 0}}, "B selection: every check suite was run on a clean copy of every candidate", sel["matrix"])
check(rec["final_session"] == "attempt2" and res["status"] == "done" and not sb.ids and sb.log[-1][0] == "close", "B: the result is the chosen attempt's; no sandbox is left")
snap = [s for s in rec["sessions"]]
check(all(stub.by_role()[s["role"] + str(s["n"])].o.get("task_snapshot") for s in snap) and all(stub.by_role()[s["role"] + str(s["n"])].o["instruction"] == TASK for s in snap),
      "B: every session (attempts, verifiers) has the same request and declares the snapshot after it; roles differ only in the note")
check(sum(s["cached_tokens"] > SYS for s in snap) == len(snap) - 1, "B: all sessions but the first start from the snapshot of system prompt + request (scripted server's model of it)")

rec2, _, env2, _, _ = run(roles(attempt=attempt_writes(WRONG_MAJ)), dict(arm="B", k=3, wall_s=60, select="self"))
check(rec2["selection"]["chosen"] == 1 and read(env2, "answer.txt") == "41" and rec2["totals"]["verification_rounds"] == 0,
      "B select=self (control): without verification the wrong majority is merged (known failure of the cheap rule)")

def verifier_lies(o):                       # candidate 1's verifier writes a real suite, sees it fail, and says PASS anyway
    n = int(o["tts_role"].replace("verifier", ""))
    out = yield ("exec", f"mkdir -p {CK} && printf '#!/bin/bash\\ngrep -qx 42 answer.txt\\n' > {CK}/run.sh; bash {CK}/run.sh; echo rc=$?")
    yield ("done", "VERDICT: PASS\nFAILURES:\n- none" if n == 1 or "rc=0" in out else "VERDICT: FAIL\nFAILURES:\n- wrong number")
rec3, _, env3, _, _ = run(roles(attempt=attempt_writes({1: 41, 2: 42}), verifier=verifier_lies), dict(arm="B", k=2, wall_s=60))
c3 = {c["n"]: c for c in rec3["selection"]["candidates"]}
check(c3[1]["verdict"] == "inconsistent" and rec3["selection"]["chosen"] == 2 and read(env3, "answer.txt") == "42", "B selection: a PASS that its own suite contradicts on a clean copy is not a PASS")

def verifier_empty(o):                      # candidate 1's verifier checks nothing (exit 0) and says PASS
    n = int(o["tts_role"].replace("verifier", ""))
    body = "exit 0" if n == 1 else "grep -qx 42 answer.txt"
    out = yield ("exec", f"mkdir -p {CK} && printf '#!/bin/bash\\n{body}\\n' > {CK}/run.sh; bash {CK}/run.sh; echo rc=$?")
    yield ("done", "VERDICT: PASS\nFAILURES:\n- none")
rec4, _, env4, _, _ = run(roles(attempt=attempt_writes({1: 41, 2: 42}), verifier=verifier_empty), dict(arm="B", k=2, wall_s=60))
c4 = {c["n"]: c for c in rec4["selection"]["candidates"]}
check(c4[1]["verdict"] == c4[2]["verdict"] == "PASS" and (c4[1]["cross_fail"], c4[2]["cross_pass"]) == (1, 1) and rec4["selection"]["chosen"] == 2,
      "B selection: a verifier that hallucinates success with an empty suite is outvoted by the other verifier's suite (cross check)")
rec4b, _, env4b, _, _ = run(roles(attempt=attempt_writes({1: 41, 2: 42}), verifier=verifier_empty), dict(arm="B", k=2, wall_s=60, cross=False))
check(rec4b["selection"]["chosen"] == 1 and "judge gave no readable choice" in rec4b["selection"]["reason"] and read(env4b, "answer.txt") == "41",
      "B without cross checks (control): the hallucinated PASS ties, the judge is asked, and without a readable choice the rank falls back to the lower number (wrong)")

def verifier_blind(o):
    yield ("done", "Looks fine.\nVERDICT: PASS\nFAILURES:\n- none")
def judge(o):
    yield ("done", "The second one matches the statement.\nCHOICE: 2")
rec5, _, env5, _, stub5 = run(roles(attempt=attempt_writes({1: 41, 2: 42}), verifier=verifier_blind, judge=judge), dict(arm="B", k=2, wall_s=60))
check(rec5["selection"]["judge"] == {"among": [1, 2], "choice": 2} and rec5["selection"]["reason"] == "judge" and read(env5, "answer.txt") == "42",
      "B selection: equal verdicts without usable suites go to one judging pass by a fresh context")
jn = stub5.by_role()["judge1"].o["attempt_note"]
check("=== attempt 1 ===" in jn and "+41" in jn and "+42" in jn and "NOT asked to do the task" in jn, "B selection: the judge sees the task and every tied candidate's diff, nothing else")
vn = stub.by_role()["verifier2"].o["attempt_note"]
check("/app/answer.txt" in vn and "+42" in vn and "wrote 42" in vn and "verifier" not in vn.lower().split("runtime:")[0], "B selection: a verifier sees the candidate's changed paths, diff and report")
check(all(w not in vn + jn for w in ("solution", "test-stdout", "ctrf", "/tests/", "/verifier")), "selection prompts name no hidden test, verifier output or solution")

rec6, _, env6, _, _ = run(roles(attempt=lambda o: iter([("done", "nothing to do")])), dict(arm="B", k=2, wall_s=60))
check(rec6["selection"]["chosen"] is None and os.listdir(env6) == ["question.txt"], "B: when no attempt changed anything nothing is merged")

def with_service(o):
    yield ("exec", "echo 42 > answer.txt; touch SERVICE")
    yield ("done", "serving")
def finalize(o):
    yield ("exec", "echo restarted > service.state")
    yield ("done", "restarted")
rec7, _, env7, _, stub7 = run(roles(attempt=with_service, finalize=finalize), dict(arm="B", k=1, wall_s=60, select="self"))
check(rec7["selection"]["processes_at_merge"] == 1 and read(env7, "service.state") == "restarted" and stub7.by_role()["finalize1"].o["attempt_note"].count("server --port 1") == 1,
      "B: work that left processes running gets one short session in the environment after the merge, told what was running")

# ---- fallbacks --------------------------------------------------------------------------------------------------------

rec8, _, env8, _, _ = run(roles(attempt=attempt_writes(WRONG_MAJ)), dict(arm="B", k=3, wall_s=60), sandboxes=False)
check(rec8["fallback"].startswith("no_isolation") and rec8["totals"]["attempts"] == 1 and rec8["sessions"][0]["sandbox"] is None and read(env8, "answer.txt") == "41",
      "fallback: without sandboxes arm B is one attempt in the environment, and says so (never attempts side by side in one environment)")
rec9, _, _, sb9, _ = run(roles(attempt=attempt_writes(WRONG_MAJ)), dict(arm="D", wall_s=60), live=[{"comm": "postgres", "cmdline": "postgres -D /data"}])
check(rec9["fallback"].startswith("live_state: postgres") and rec9["totals"]["attempts"] == 1 and not [l for l in sb9.log if l[0] == "create"], "fallback: running state in the environment means no copies (arm D runs as one attempt)")

def old(arm):
    stub = Stub(roles(attempt=attempt_writes({1: 42}))); stub.old_server = True
    env, execute = environment()
    t = Tts(stub.base, TASK, execute, "/app", OPTS, dict(arm=arm, wall_s=30, poll_s=1))
    try: res, _, rec = asyncio.run(t.run()); return rec, stub
    except RuntimeError as e: return str(e), stub
    finally: stub.close()
r_b, s_b = old("B"); r_a, s_a = old("A")
check(isinstance(r_b, str) and "attempt_note" in r_b and not s_b.sessions, "old server: arms that need a note refuse to run on a server that would ignore it (no session is opened)", r_b)
check(isinstance(r_a, dict) and "task_snapshot" not in s_a.sessions["s1"].o, "old server: arm A runs, without the snapshot option")

# ---- budgets ----------------------------------------------------------------------------------------------------------

def long_attempt(o):
    for i in range(30): yield ("exec", f"echo {i} >> log.txt")
    yield ("done", "finished")
recb, _, _, _, stubb = run(roles(attempt=long_attempt, verifier=verifier_honest), dict(arm="B", k=2, wall_s=60, token_budget=2000, verifier_tokens=400))
ss = recb["sessions"]
check(all(s["granted_tokens"] is not None and s["generated_tokens"] <= s["granted_tokens"] for s in ss if s["status"] != "not_started"), "token budget: no session generated more than it was granted",
      [(s["role"], s["granted_tokens"], s["generated_tokens"]) for s in ss])
check(recb["totals"]["generated_tokens"] <= 2000 and recb["budget"]["tokens_used"] == recb["totals"]["generated_tokens"], "token budget: the trial's total is within the budget", recb["totals"]["generated_tokens"])
check([s["granted_tokens"] for s in ss if s["role"] == "attempt"] == [700, 700] and all(s["stopped_by"] == "token_budget" for s in ss if s["role"] == "attempt"),
      "token budget: attempts share attempt_share of it equally and are stopped by it")
recn, _, _, _, _ = run(roles(attempt=long_attempt, verifier=verifier_honest), dict(arm="B", k=2, wall_s=60, token_budget=1400, attempt_share=0.98, verify_share=0.01))
ns = [s for s in recn["sessions"] if s["role"] == "verifier"]
check(ns and all(s["generated_tokens"] <= max(1, s["granted_tokens"] or 0) for s in ns) and recn["totals"]["generated_tokens"] <= 1400, "token budget: selection gets only what the attempts left")
def sleeper(o):
    yield ("exec", "echo started > answer.txt")
    yield ("sleep", 600)
t0 = time.time()
recw, _, envw, _, _ = run(roles(attempt=sleeper, verifier=verifier_honest), dict(arm="B", k=2, wall_s=8, select="self"))
el = time.time() - t0
aw = [s for s in recw["sessions"] if s["role"] == "attempt"]
check(all(s["stopped_by"] == "wall" and 4.5 <= s["wall_s"] <= 7.0 for s in aw), "wall budget: attempts are stopped at attempt_share of it (5.6 s of 8 s)", [(s["status"], s["wall_s"]) for s in aw])
check(el <= 8 + 3 and read(envw, "answer.txt") == "started" and recw["budget"]["wall_used_s"] <= 8 + 1, "wall budget: selection and merge fit in the rest; unfinished work is still merged", round(el, 1))
def burner(o):
    for i in range(200):
        yield ("gen", "", 100)
        yield ("sleep", 0.3)
recg, _, _, _, _ = run(roles(attempt=burner), dict(arm="B", k=2, wall_s=60, gpu_budget_s=3.0, select="self"))
check(all(s["stopped_by"] == "gpu_budget" for s in recg["sessions"] if s["role"] == "attempt") and 3.0 <= recg["budget"]["gpu_used_s"] <= 3.0 + 2 * 1.5,
      "GPU budget: all sessions stop when their GPU seconds together reach it (overshoot bounded by one polling period per session)", recg["budget"]["gpu_used_s"])
check(any(s["what"].startswith("gpu_budget") for s in recg["budget"]["stops"]), "budgets: every stop is recorded with its cause")
recz, _, _, _, _ = run(roles(attempt=long_attempt), dict(arm="D", wall_s=60, token_budget=500, switches=2, slice=0.5, min_attempt_s=0))
dz = [(s["status"], s["granted_tokens"], s["generated_tokens"]) for s in recz["sessions"]]
check(recz["totals"]["generated_tokens"] <= 500 and dz[0][1] == 250 and dz[-1][0] in ("budget", "not_started"), "token budget (D): each attempt but the last may use half of what is left; nothing starts without tokens", dz)

# ---- C: generator / verifier ------------------------------------------------------------------------------------------

def solver(o):
    n = int(o["tts_role"].replace("solver", ""))
    fixed = "but 6 x 7 is 42" in o.get("attempt_note", "")
    yield ("exec", f"echo {42 if fixed else 41} > answer.txt")
    yield ("done", f"solver {n} wrote the answer")
recc, resc, envc, sbc, stubc = run(roles(solver=solver, verifier=verifier_honest), dict(arm="C", wall_s=60, rounds=2))
order = [s["role"] + str(s["n"]) for s in recc["sessions"]]
check(order == ["solver1", "verifier1", "solver2", "verifier2"] and [r["verdict"] for r in recc["selection"]["rounds"]] == ["FAIL", "PASS"], "C: solver, verifier (FAIL), solver, verifier (PASS), stop", order)
n2 = stubc.by_role()["solver2"].o["attempt_note"]
check("answer.txt holds 41, but 6 x 7 is 42" in n2 and "the check may be wrong" in n2 and "attempt_note" not in stubc.by_role()["solver1"].o, "C: the verifier's concrete failures reach the next solver; the first solver has no note")
check(read(envc, "answer.txt") == "42" and not os.path.exists(os.path.join(envc, CK)) and [s["sandbox"] for s in recc["sessions"]] == [None, 1, None, 2],
      "C: solvers work in the environment, each verifier in a fresh copy of it; a verifier's files never reach the environment")
vnote = stubc.by_role()["verifier1"].o["attempt_note"]
check("solver 1 wrote the answer" in vnote and "a claim, not evidence" in vnote, "C: the verifier is given the solver's report as a claim")
def solver_stubborn(o):
    yield ("exec", "echo 41 > answer.txt")
    yield ("done", "done")
reccb, _, _, _, _ = run(roles(solver=solver_stubborn, verifier=verifier_honest), dict(arm="C", wall_s=60, rounds=1))
check([s["role"] for s in reccb["sessions"]] == ["solver", "verifier", "solver", "verifier"] and reccb["totals"]["verification_rounds"] == 2 and reccb["totals"]["attempts"] == 2,
      "C: rounds are bounded (rounds=1: at most one further solver session)")
recch, _, envch, _, _ = run(roles(solver=solver_stubborn, verifier=lambda o: iter([("done", "It works!")])), dict(arm="C", wall_s=60))
check([r["verdict"] for r in recch["selection"]["rounds"]] == ["unknown"] and recch["totals"]["attempts"] == 1, "C: a verifier without a readable verdict ends the loop (recorded as unknown, not as PASS)")
reccn, _, _, _, _ = run(roles(solver=solver_stubborn), dict(arm="C", wall_s=60), sandboxes=False)
check(reccn["fallback"].startswith("no_isolation") and reccn["totals"]["verification_rounds"] == 0 and reccn["totals"]["attempts"] == 1, "C fallback: without sandboxes the solver's work is not verified, and the record says so")

# ---- D: strategy switch -----------------------------------------------------------------------------------------------

def stalls_then_works(o):
    n = int(o["tts_role"].replace("attempt", ""))
    if n == 1:
        yield ("exec", "echo junk > first_try.txt; make all")
        yield ("stall",); yield ("stall",)
        yield ("sleep", 600)
    else:
        out = yield ("exec", "ls; echo 42 > answer.txt")
        yield ("done", "saw " + " ".join(out.split()))
recd, resd, envd, sbd, stubd = run(roles(attempt=stalls_then_works), dict(arm="D", wall_s=40, slice=0))
sd = recd["sessions"]
check([s["status"] for s in sd] == ["stalled", "done"] and recd["totals"]["switches"] == 1 and recd["selection"]["chosen"] == 2, "D: an attempt with two stall verdicts is stopped, a second one finishes", [s["status"] for s in sd])
n2 = stubd.by_role()["attempt2"].o["attempt_note"]
check("status `stalled`" in n2 and "make all" in n2 and "exit 2" in n2 and "materially different approach" in n2 and "/app/first_try.txt" in n2 and "attempt_note" not in stubd.by_role()["attempt1"].o,
      "D: the new attempt is told how the first one ended, what it ran, what failed and what it had changed", n2[:300])
check(stubd.by_role()["attempt2"].text == "saw question.txt" and read(envd, "answer.txt") == "42" and not os.path.exists(os.path.join(envd, "first_try.txt")),
      "D: the new attempt starts from the untouched environment (not from the failed attempt's files); only its work is merged")
check([l[2] for l in sbd.log if l[0] == "create"] == [None, None], "D: every attempt's sandbox is made from the environment, never from another attempt")
def never(o):
    yield ("exec", "echo partial > answer.txt")
    yield ("sleep", 600)
t0 = time.time()
rece, _, enve, _, _ = run(roles(attempt=never), dict(arm="D", wall_s=9, switches=1, slice=0.5, min_attempt_s=1))
se = rece["sessions"]
check(len(se) == 2 and 3.0 <= se[0]["wall_s"] <= 6.0 and all(s["stopped_by"] == "wall" for s in se) and time.time() - t0 <= 9 + 3, "D: an attempt that neither stalls nor ends is stopped at its share of the time (slice)", [(s["status"], s["wall_s"]) for s in se])
check(rece["selection"]["chosen"] == 2 and "none ended by itself" in rece["selection"]["reason"] and read(enve, "answer.txt") == "partial", "D: when no attempt ends by itself the latest attempt with changes is merged")
recf, _, _, _, _ = run(roles(attempt=stalls_then_works), dict(arm="D", wall_s=40, switches=0))
check(recf["totals"]["switches"] == 0 and len(recf["sessions"]) == 1, "D: switches are bounded (0: one attempt, never stopped for stalling)")

import branch_sandbox
check(all(branch_sandbox.IDLE.match(c) for c in ("sh -c sleep infinity", "sleep infinity", "tini -- sh -c sleep infinity", "/bin/bash -c exec sleep 1d")) and
      not any(branch_sandbox.IDLE.match(c) for c in ("sh -c sleep 5; ./server", "sh -c ./server", "postgres -D /data", "sh server.sh", "bash -c sleep 1 && nginx")),
      "live state: a shell that only runs the keep-alive below an init (tini) is not running state; a shell that runs anything else is")

# ---- F and H: shared levels ---------------------------------------------------------------------------------------------

def scout(o):
    out = yield ("exec", "ls; echo scouted > scout_was_here.txt")
    yield ("done", "REPORT: the environment holds " + " ".join(out.split()))
def lead(o):
    n = o["tts_role"].replace("lead", "")
    yield ("exec", "ls")
    yield ("done", f"PLAN-{n}: compute, write answer.txt, read it back")
FH = {1: 41, 2: 42, 3: 41, 4: 41}
recF, resF, envF, sbF, stubF = run(roles(scout=scout, attempt=attempt_writes(FH)), dict(arm="F", k=4, wall_s=60, select="self"))
bF = stubF.by_role()
order = [stubF.sessions[i].o["tts_role"] for i in stubF.order]
notesF = [bF[f"attempt{n}"].o.get("shared_notes") for n in (1, 2, 3, 4)]
check(order[0] == "scout1" and order[1] == "attempt1" and sorted(order[2:]) == ["attempt2", "attempt3", "attempt4"], "F: the scout runs first, then the attempts", order)
check(all(x == notesF[0] for x in notesF) and len(notesF[0]) == 1 and "REPORT: the environment holds question.txt" in notesF[0][0] and "not evidence" in notesF[0][0]
      and all("attempt_note" not in bF[f"attempt{n}"].o for n in (1, 2, 3, 4)), "F: every attempt starts from the same single shared level, the scout's report; no private note", notesF[0])
check(all(bF[f"attempt{n}"].gen_at_open.get("attempt1", 0) > 0 for n in (2, 3, 4)) and "attempt1" not in bF["attempt1"].gen_at_open,
      "F: the first attempt of the level is opened alone, its siblings only after it has generated (they start from its snapshot)")
cF = {s["role"] + str(s["n"]): s["cached_tokens"] for s in recF["sessions"]}
lvl = len(notesF[0][0]) // 4
check(cF["attempt1"] == SYS + len(TASK) // 4 and all(cF[f"attempt{n}"] == SYS + len(TASK) // 4 + lvl for n in (2, 3, 4)),
      "F: attempt 1 evaluates the shared level once (from the request's snapshot); attempts 2-4 take it from the snapshot (scripted server's model)", cF)
check(all("scout_was_here" not in bF[f"attempt{n}"].text for n in (1, 2, 3, 4)) and not os.path.exists(os.path.join(envF, "scout_was_here.txt")) and read(envF, "answer.txt") == "41",
      "F isolation: what the scout did is in no attempt's sandbox and not in the environment; the merged work is an attempt's")
check(recF["tree"] == {"root": "report", "root_chars": len(notesF[0][0]), "groups": []} and recF["totals"]["attempts"] == 4 and recF["by_role"]["scout"]["sessions"] == 1
      and [s["shared_levels"] for s in recF["sessions"]] == [0, 1, 1, 1, 1], "F: the record has the tree (root from a report) and the levels each session shared")
def scout_cut(o):
    yield ("exec", "ls")
    yield ("sleep", 30)
recF2, _, _, _, stubF2 = run(roles(scout=scout_cut, attempt=attempt_writes(FH)), dict(arm="F", k=2, wall_s=20, select="self", scout_share=0.2))
n2 = stubF2.by_role()["attempt1"].o.get("shared_notes", [""])[0]
check(recF2["tree"]["root"] == "commands" and "$ ls" in n2 and "question.txt" in n2 and "stopped before it wrote a report" in n2 and recF2["sessions"][0]["stopped_by"] == "wall",
      "F: a scout that is stopped at its share of the time leaves its commands and their outputs as the shared level (nothing is generated for it)", n2[:200])
def scout_mute(o):
    yield ("done", "")
recF3, _, envF3, _, stubF3 = run(roles(scout=scout_mute, attempt=attempt_writes(FH)), dict(arm="F", k=2, wall_s=30, select="self"))
check(recF3["tree"]["root"] is None and all("shared_notes" not in stubF3.by_role()[f"attempt{n}"].o for n in (1, 2)) and read(envF3, "answer.txt") == "41",
      "F: without any report the attempts run without a shared level (recorded), and the trial goes on")

recH, resH, envH, sbH, stubH = run(roles(scout=scout, lead=lead, attempt=attempt_writes(FH)), dict(arm="H", k=4, groups=2, wall_s=60, select="self"))
bH = stubH.by_role()
order = [stubH.sessions[i].o["tts_role"] for i in stubH.order]
check(order[0] == "scout1" and order[1:3] == ["lead1", "lead2"] and sorted(order[3:]) == ["attempt1", "attempt2", "attempt3", "attempt4"], "H: scout, then the two leads, then the four workers", order)
root = bH["lead1"].o["shared_notes"]
ln = [bH[f"lead{g}"].o["attempt_note"] for g in (1, 2)]
check(len(root) == 1 and root == bH["lead2"].o["shared_notes"] and housho_tts.STRATEGIES[1] in ln[0] and housho_tts.STRATEGIES[2] in ln[1] and all("NOT asked to do the task" in x for x in ln),
      "H: both leads start from the root level (the scout's report) and get different fixed lines of attack")
wl = {n: bH[f"attempt{n}"].o["shared_notes"] for n in (1, 2, 3, 4)}
check(all(len(x) == 2 and x[0] == root[0] for x in wl.values()) and wl[1] == wl[2] and wl[3] == wl[4] and "PLAN-1" in wl[1][1] and "PLAN-2" in wl[3][1] and "PLAN-2" not in wl[1][1],
      "H: a worker starts from root + ITS group's plan; workers of a group have identical levels, groups differ in the second level")
cH = {s["role"] + str(s["n"]): s["cached_tokens"] for s in recH["sessions"]}
t_, r_, g1, g2 = len(TASK) // 4, len(root[0]) // 4, len(wl[1][1]) // 4, len(wl[3][1]) // 4
check(cH["lead1"] == SYS + t_ and cH["lead2"] == SYS + t_ + r_ and cH["attempt1"] == cH["attempt3"] == SYS + t_ + r_ and cH["attempt2"] == SYS + t_ + r_ + g1 and cH["attempt4"] == SYS + t_ + r_ + g2,
      "H: forks of forks - lead 1 makes the root level from the request's snapshot; the first worker of each group makes the group level from the root's; its sibling starts from the group's", cH)
check(bH["lead2"].gen_at_open.get("lead1", 0) > 0 and bH["attempt2"].gen_at_open.get("attempt1", 0) > 0 and bH["attempt4"].gen_at_open.get("attempt3", 0) > 0,
      "H: in every level the first session is opened alone and its sibling after it has generated")
check(recH["tree"]["groups"] == [{"group": 1, "line": 1, "plan": True, "plan_chars": len("PLAN-1: compute, write answer.txt, read it back"), "workers": [1, 2]},
                                 {"group": 2, "line": 2, "plan": True, "plan_chars": len("PLAN-2: compute, write answer.txt, read it back"), "workers": [3, 4]}]
      and recH["by_role"]["lead"]["sessions"] == 2 and recH["totals"]["sessions"] == 7 and not sbH.ids, "H: the record has the tree (groups, their line, their workers); no sandbox is left", recH["tree"])
check(read(envH, "answer.txt") == "41" and not os.path.exists(os.path.join(envH, "scout_was_here.txt")) and recH["selection"]["chosen"] == 1 and recH["totals"]["verification_rounds"] == 0,
      "H (select=self): no verification; the cheap rule merges the majority's candidate")
def lead_one(o):
    if o["tts_role"] == "lead2": yield ("sleep", 30)
    else:
        yield ("exec", "ls"); yield ("done", "PLAN-1: steps")
recH2, _, _, _, stubH2 = run(roles(scout=scout, lead=lead_one, attempt=attempt_writes(FH)), dict(arm="H", k=4, groups=2, wall_s=30, select="self", scout_share=0.1, plan_share=0.1))
o3 = stubH2.by_role()["attempt3"].o
check(len(o3["shared_notes"]) == 1 and housho_tts.STRATEGIES[2] in o3.get("attempt_note", "") and len(stubH2.by_role()["attempt1"].o["shared_notes"]) == 2 and recH2["tree"]["groups"][1]["plan"] is False,
      "H: a group whose lead wrote no plan in its time works from the root level with the group's line of attack as a note")

# arm 5 of the comparison: hierarchical + independent verification + retry
def verifier_h(o):
    out = yield ("exec", f"mkdir -p {CK} && printf '#!/bin/bash\\ngrep -qx 42 answer.txt\\n' > {CK}/run.sh && chmod +x {CK}/run.sh; bash {CK}/run.sh; echo rc=$?; cat answer.txt")
    if "rc=0" in out: yield ("done", "VERDICT: PASS\nFAILURES:\n- none")
    else: yield ("done", f"VERDICT: FAIL\nFAILURES:\n- answer.txt holds {out.split()[-1]}, but 6 x 7 is 42")
def retry_fix(o):
    out = yield ("exec", "cat answer.txt; echo 42 > answer.txt")
    yield ("done", "fixed; it held " + out.strip())
ALLBAD = {1: 41, 2: 41, 3: 40, 4: 40}
recV, resV, envV, sbV, stubV = run(roles(scout=scout, lead=lead, attempt=attempt_writes(ALLBAD), verifier=verifier_h, retry=retry_fix),
                                   dict(arm="H", k=4, groups=2, wall_s=90, select="verify", retry=1, attempt_share=0.5, verify_share=0.2, retry_share=0.2))
rn = stubV.by_role()["retry1"].o
ch = recV["selection"]["chosen"]
src = next(s["sandbox"] for s in recV["sessions"] if s["role"] == "attempt" and s["n"] == ch)
rb = next(s["sandbox"] for s in recV["sessions"] if s["role"] == "retry")
check(recV["selection"]["chosen_verdict"] == "FAIL" and recV["totals"]["retries"] == 1 and "but 6 x 7 is 42" in rn["attempt_note"] and "the check may be wrong" in rn["attempt_note"],
      "H + verification + retry: when every candidate fails its independent check, one further session is told the chosen candidate's concrete failures")
check(("create", rb, src) in sbV.log and stubV.by_role()["retry1"].text == f"fixed; it held {ALLBAD[ch]}" and read(envV, "answer.txt") == "42" and recV["selection"]["retries"] == [{"n": 1, "status": "done", "failures_given": 1, "merged": True}]
      and recV["final_session"] == "retry1", "retry: it works in a copy of the chosen candidate (that candidate's files), and the repaired copy is what is merged", recV["selection"]["retries"])
check(all(w not in rn["attempt_note"] + stubV.by_role()["verifier1"].o["attempt_note"] for w in ("solution", "test-stdout", "ctrf", "/tests/", "/verifier", "reward")),
      "retry: what it is told comes from the arm's own verifier session only (no hidden test, verifier output or reward is named)")
recV2, _, envV2, _, stubV2 = run(roles(scout=scout, lead=lead, attempt=attempt_writes({1: 41, 2: 42, 3: 41, 4: 41}), verifier=verifier_h, retry=retry_fix),
                                 dict(arm="H", k=4, groups=2, wall_s=90, select="verify", retry=1, attempt_share=0.5, verify_share=0.2, retry_share=0.2))
check(recV2["selection"]["chosen"] == 2 and recV2["totals"]["retries"] == 0 and "retry1" not in stubV2.by_role() and read(envV2, "answer.txt") == "42",
      "retry: none when the chosen candidate passed its check (the verified candidate wins against the majority, as in B)")
def retry_hangs(o):
    yield ("exec", "echo 99 > answer.txt"); yield ("sleep", 60)
recV3, _, envV3, _, _ = run(roles(scout=scout, lead=lead, attempt=attempt_writes(ALLBAD), verifier=verifier_h, retry=retry_hangs),
                            dict(arm="H", k=4, groups=2, wall_s=24, select="verify", retry=1, attempt_share=0.5, verify_share=0.2, retry_share=0.2))
check(recV3["selection"]["retries"][0]["merged"] is False and read(envV3, "answer.txt") == str(ALLBAD[recV3["selection"]["chosen"]]) and recV3["final_session"].startswith("attempt"),
      "retry: a retry that does not end by itself is not merged; the candidate as it was verified is", recV3["selection"]["retries"])
recV4, _, _, _, stubV4 = run(roles(attempt=attempt_writes(ALLBAD), verifier=verifier_h, retry=retry_fix), dict(arm="B", k=2, wall_s=60, select="self", retry=1, attempt_share=0.5, verify_share=0.2, retry_share=0.2))
check(recV4["totals"]["retries"] == 0 and "retry1" not in stubV4.by_role(), "retry: never without independent verification (select=self has no failures to act on)")

# rebuttal: a critic between verification and retry
check(housho_tts.parse_rebuttal("x\nREBUTTAL: DEFECTS\nDEFECTS:\n- a\n- b") == ("DEFECTS", ["a", "b"]) and housho_tts.parse_rebuttal("REBUTTAL: HOLDS\nDEFECTS:\n- none") == ("HOLDS", [])
      and housho_tts.parse_rebuttal("REBUTTAL: HOLDS\nDEFECTS:\n- x is wrong")[0] == "unknown" and housho_tts.parse_rebuttal("REBUTTAL: DEFECTS\nDEFECTS:\n- none")[0] == "unknown" and housho_tts.parse_rebuttal("it holds")[0] == "unknown",
      "rebuttal: only a last line HOLDS without defects or DEFECTS with defects is readable")
RB = dict(arm="H", k=4, groups=2, wall_s=90, select="verify", retry=1, rebut=True, attempt_share=0.4, verify_share=0.15, rebut_share=0.15, retry_share=0.2)
def verifier_lenient(o):                    # says PASS for anything
    yield ("exec", "cat answer.txt"); yield ("done", "VERDICT: PASS\nFAILURES:\n- none")
def critic_real(o):
    out = yield ("exec", "cat answer.txt; echo critic > critic_was_here.txt")
    if out.split()[0] == "42": yield ("done", "REBUTTAL: HOLDS\nDEFECTS:\n- none")
    else: yield ("done", f"REBUTTAL: DEFECTS\nDEFECTS:\n- answer.txt holds {out.split()[0]} but 6 x 7 is 42 (cat answer.txt)")
recR, _, envR, sbR, stubR = run(roles(scout=scout, lead=lead, attempt=attempt_writes(ALLBAD), verifier=verifier_lenient, critic=critic_real, retry=retry_fix), RB)
cn, rn = stubR.by_role()["critic1"].o["attempt_note"], stubR.by_role()["retry1"].o["attempt_note"]
check(recR["selection"]["chosen_verdict"] == "PASS" and recR["selection"]["rebuttal"] == {"verifier_verdict": "PASS", "result": "DEFECTS", "defects": 1, "overruled_verifier": True} and recR["totals"]["rebuttals"] == 1,
      "rebuttal: the critic finds a defect in a candidate its verifier passed (the verdict is overruled and recorded)", recR["selection"].get("rebuttal"))
check("but 6 x 7 is 42" in rn and recR["totals"]["retries"] == 1 and read(envR, "answer.txt") == "42" and not os.path.exists(os.path.join(envR, "critic_was_here.txt")) and recR["final_session"] == "retry1",
      "rebuttal: the retry is told the critic's defects and repairs a copy; nothing of the critic's own copy reaches the environment")
check("The checker's verdict: PASS" in cn and "It listed no failures" in cn and "/app/answer.txt" in cn and "You are the critic" in cn and all(w not in cn for w in ("solution", "test-stdout", "ctrf", "/tests/", "/verifier", "reward")),
      "rebuttal: the critic sees the candidate's changes and the arm's own verifier's verdict, nothing of a hidden test")
def verifier_strict(o):                     # says FAIL for anything, with an invented failure
    yield ("exec", "cat answer.txt"); yield ("done", "VERDICT: FAIL\nFAILURES:\n- answer.txt must end with two newlines")
recR2, _, envR2, _, stubR2 = run(roles(scout=scout, lead=lead, attempt=attempt_writes({1: 42, 2: 42, 3: 42, 4: 42}), verifier=verifier_strict, critic=critic_real, retry=retry_fix), RB)
check(recR2["selection"]["rebuttal"]["result"] == "HOLDS" and recR2["selection"]["rebuttal"]["overruled_verifier"] is True and recR2["totals"]["retries"] == 0 and "retry1" not in stubR2.by_role()
      and read(envR2, "answer.txt") == "42" and "must end with two newlines" in stubR2.by_role()["critic1"].o["attempt_note"],
      "rebuttal: a verifier's failure that the critic tests and rejects starts no retry; the candidate is merged as it is")
def critic_mute(o):
    yield ("done", "I am not sure.")
recR3, _, envR3, _, stubR3 = run(roles(scout=scout, lead=lead, attempt=attempt_writes(ALLBAD), verifier=verifier_h, critic=critic_mute, retry=retry_fix), RB)
check(recR3["selection"]["rebuttal"]["result"] == "unknown" and recR3["totals"]["retries"] == 1 and "but 6 x 7 is 42" in stubR3.by_role()["retry1"].o["attempt_note"] and read(envR3, "answer.txt") == "42",
      "rebuttal: an unreadable critic changes nothing; the verifier's verdict and failures stand")
recR4, _, _, _, stubR4 = run(roles(scout=scout, lead=lead, attempt=attempt_writes(ALLBAD), verifier=verifier_h, retry=retry_fix), dict(RB, rebut=False))
check("rebuttal" not in recR4["selection"] and "critic1" not in stubR4.by_role() and recR4["totals"]["rebuttals"] == 0 and recR4["totals"]["retries"] == 1, "rebuttal: off by default path (arm 5 as registered has no critic)")
recR5, _, _, _, stubR5 = run(roles(scout=scout, lead=lead, attempt=attempt_writes(FH)), dict(arm="H", k=4, groups=2, wall_s=60, select="self", lead_reasoning="low"))
check(all(stubR5.by_role()[f"lead{g}"].o.get("reasoning") == "low" for g in (1, 2)) and all("reasoning" not in stubR5.by_role()[k].o for k in ("scout1", "attempt1", "attempt4"))
      and all("reasoning" not in stubH.by_role()[f"lead{g}"].o for g in (1, 2)), "lead_reasoning: only the leads get the reasoning strength; without the option nobody does")

recT, _, _, _, _ = run(roles(scout=scout, lead=lead, attempt=long_attempt, verifier=verifier_h), dict(arm="H", k=4, groups=2, wall_s=60, token_budget=4000, scout_tokens=400, plan_tokens=300, select="self", attempt_share=0.9, verify_share=0.05))
gT = {s["role"] + str(s["n"]): s["granted_tokens"] for s in recT["sessions"]}
usedT = {s["role"] + str(s["n"]): s["generated_tokens"] for s in recT["sessions"]}
check(gT["scout1"] == 400 and gT["lead1"] == gT["lead2"] == 300 and len({gT[f"attempt{n}"] for n in (1, 2, 3, 4)}) == 1 and recT["totals"]["generated_tokens"] <= 4000
      and all(usedT[k] <= gT[k] for k in gT if gT[k] is not None), "token budget (H): scout and leads are bounded by their caps, the workers share what is left equally, the trial stays within its budget", (gT, usedT))
check(gT["attempt1"] == int((4000 - usedT["scout1"] - usedT["lead1"] - usedT["lead2"]) * 0.9) // 4, "token budget (H): what scout and leads did not use goes to the workers", gT)

def old_feat(arm):
    stub = Stub(roles(scout=scout, lead=lead, attempt=attempt_writes(FH))); stub.features = ["attempt_note", "task_snapshot"]
    env, execute = environment()
    try: asyncio.run(Tts(stub.base, TASK, execute, "/app", OPTS, dict(arm=arm, wall_s=30, poll_s=1, k=2)).run()); return "ran", stub
    except RuntimeError as e: return str(e), stub
r_f, s_f = old_feat("F"); r_h, s_h = old_feat("H")
check("shared_notes" in r_f and "shared_notes" in r_h and not s_f.sessions and not s_h.sessions, "older server: arms F and H refuse a server that would ignore shared levels (no session is opened)", r_f)
recFb, _, envFb, _, _ = run(roles(scout=scout, attempt=attempt_writes(FH)), dict(arm="H", k=4, wall_s=60), sandboxes=False)
check(recFb["fallback"].startswith("no_isolation") and recFb["totals"]["attempts"] == 1 and [s["role"] for s in recFb["sessions"]] == ["attempt"], "fallback: without sandboxes arms F and H are one attempt in the environment (no scout, no lead)")
# ---- accounting -------------------------------------------------------------------------------------------------------

def totals_from_server(stub):
    led = [stub.ledger(s) for s in stub.sessions.values()]
    return {"generated_tokens": sum(l["generated"]["total"] for l in led), "prompt_rows": sum(l["prefill"]["total"] for l in led),
            "cached_tokens": sum(l["prefill"]["not_evaluated"]["snapshot_cached"] for l in led), "rows": sum(l["gpu"]["rows"] for l in led),
            "gpu_row_share_s": round(sum(l["gpu"]["gpu_row_share_s"] for l in led), 6)}
runs = [run(roles(attempt=attempt_writes(WRONG_MAJ), verifier=verifier_honest), dict(arm="B", k=3, wall_s=60)) for _ in range(2)]
ta, tb = runs[0][0]["totals"], runs[1][0]["totals"]
srv = totals_from_server(runs[0][4])
check(all(ta[k] == v for k, v in srv.items()), "accounting: the record's sums equal the server's ledger, session by session", (ta, srv))
check(ta == tb and ta["attempts"] == 3 and ta["verification_rounds"] == 2 and ta["sessions"] == 5, "accounting: two runs of the same trial give the same numbers", (ta, tb))
br = runs[0][0]["by_role"]
check(sum(r["generated_tokens"] for r in br.values()) == ta["generated_tokens"] and br["attempt"]["sessions"] == 3 and br["verifier"]["sessions"] == 2 and
      abs(sum(r["gpu_row_share_s"] for r in br.values()) - ta["gpu_row_share_s"]) < 1e-6, "accounting: per role (attempts, verifiers) adds up to the total")
need = {"generated_tokens", "prompt_rows", "cached_tokens", "rows", "gpu_row_share_s", "gpu_step_s", "attempts", "verification_rounds", "switches", "sessions", "turns", "tool_calls"}
tH = recH["totals"]; srvH = totals_from_server(stubH)
check(all(tH[k] == v for k, v in srvH.items()) and sum(r["generated_tokens"] for r in recH["by_role"].values()) == tH["generated_tokens"], "accounting (H): scout, leads and workers add up to the server's ledger", (tH, srvH))
need |= {"retries", "rebuttals"}
check(need <= set(ta) and {"wall_budget_s", "wall_used_s", "token_budget", "tokens_used", "gpu_budget_s", "gpu_used_s", "stops"} <= set(runs[0][0]["budget"]), "accounting: every arm's record has the same fields")
check(all({"result", "trace"}.isdisjoint(s) for s in runs[0][0]["sessions"]) and not {"patch", "report"} & set(runs[0][0]["selection"]["candidates"][0]),
      "accounting: the record keeps numbers and decisions, not transcripts or diffs")

print(f"\n{len(results) - len(fails)} of {len(results)} checks passed")
if len(sys.argv) > 1: json.dump({"checks": results, "passed": len(results) - len(fails), "failed": len(fails)}, open(sys.argv[1], "w"), indent=1)
sys.exit(len(fails))
