#!/usr/bin/env python3
"""Adaptive fork on the REAL server and the REAL branch sandboxes, without a GPU.

    tests/af_mock_e2e.py <housho-serve-mock> <muse model.gguf> [output.json]

housho-serve-mock is housho-serve on the scripted engine (the model file's tokenizer and chat format; replies from
tests/data/af_mock_replies.json, chosen by the last matching text of the prompt). The task environment is a
throw-away container; branches and the independent checker run in sandboxes of benchmarks/harness/branch_sandbox.py.
Nothing here says anything about a model's ability. What is shown:

  off         without the option nothing forks and no counter moves
  no trigger  with the option, a task that goes well: no fork, no sandbox, no extra generation
  trigger     the same failure three times -> ONE fork; every branch a different hypothesis, in its own sandbox; the
              environment is untouched while they run; the attempt whose own check passes is adopted (its state and
              its files), the others are told to end at once; nothing of them reaches the environment
  cost        a fork that is due but cannot be paid for is not made (counted), and the agent goes on
  limits      af_max_forks = 0: never a fork
  decompose   the agent's own `FORK: decompose` with its parts: no plan is generated, no branch is adopted, the parts
              come back as patches and the environment stays as it was (two histories are never combined)
  verify      af_verify: the finished work is checked by an agent with an EMPTY context in a copy of the environment;
              a stated failure returns to the agent as a message and it repairs the work in its own state
  ask verify  the agent's own `FORK: verify`
  accounting  generated tokens of plan, branches and checker are in the session's ledger record; the fork stays
              inside its bound; a token grant bounds lead and branches together
  tts         the path the GPU slots use: orchestrator arm A with the relay for forks inside the session

Exit status: number of failed checks."""
import asyncio, json, os, subprocess, sys, tempfile, time, urllib.request, uuid

W = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(W, "benchmarks", "harness"))
from housho_client import _call, run_session
from housho_tts import Tts, ledger_numbers
from branch_sandbox import Sandboxes

BIN, MODEL = sys.argv[1], sys.argv[2]
PORT = int(os.environ.get("PORT", 8198)); BASE = f"http://127.0.0.1:{PORT}"
IMAGE = os.environ.get("IMAGE", "python:3.12-slim")
results, fails = [], []
def check(ok, what, detail=""):
    print(("PASS " if ok else "FAIL ") + what + (f"  [{detail}]" if detail and not ok else ""), flush=True)
    results.append({"check": what, "ok": bool(ok), "detail": str(detail)[:300]})
    if not ok: fails.append(what)

tmp = tempfile.mkdtemp(prefix="af_e2e_", dir=os.environ.get("SERVE_TEST_TMP") or None)
env = dict(os.environ, HOUSHO_CHAT_DATE="2026-12-24", HOUSHO_MOCK_REPLIES=os.path.join(W, "tests", "data", "af_mock_replies.json"), HOUSHO_MOCK_STEP_MS="1", HOUSHO_PREFIX_WAIT="1")
srv = subprocess.Popen([BIN, "--model", MODEL, "--seqs", "24", "--ctx-per-seq", "8192", "--snapshots", "12", "--port", str(PORT), "--data", os.path.join(tmp, "data")],
                       stdout=open(os.path.join(tmp, "server.log"), "w"), stderr=subprocess.STDOUT, env=env)
containers = []
CHECK_SH = "if [ \"$(cat /app/out.txt 2>/dev/null)\" = beta ]; then echo CHECK-OK; else echo \"CHECK-BAD: out.txt is not what is wanted\"; exit 1; fi"

class Env:
    """A task container with the relay for sandbox operations, as the harness adapter provides it."""
    def __init__(self, sandboxes=True):
        self.name = "housho-af-" + uuid.uuid4().hex[:10]
        subprocess.run(["docker", "run", "-d", "--rm", "--name", self.name, "--network", "none", "--memory", "1g", "--cpus", "1", "--pids-limit", "256", IMAGE, "sh", "-c",
                        "mkdir -p /app && sleep 1800"], check=True, stdout=subprocess.DEVNULL)
        containers.append(self.name)
        subprocess.run(["docker", "exec", "-i", self.name, "sh", "-c", "cat > /app/check.sh"], input=CHECK_SH.encode(), check=True)
        self.sb = Sandboxes(self.name) if sandboxes else None
        self.ops, self.seen = [], []          # sandbox operations; the environment's out.txt when a branch's changes were read
    def execute(self, command, timeout_s):
        r = subprocess.run(["docker", "exec", "-w", "/app", self.name, "bash", "-c", command], capture_output=True, timeout=timeout_s + 30)
        return r.returncode, (r.stdout + r.stderr).decode("utf-8", "replace")
    async def aexecute(self, command, timeout_s): return await asyncio.to_thread(self.execute, command, timeout_s)
    def cat(self, path="/app/out.txt"):
        r = subprocess.run(["docker", "exec", self.name, "cat", path], capture_output=True)
        return r.stdout.decode().strip() if r.returncode == 0 else None
    def ls(self): return sorted(subprocess.run(["docker", "exec", self.name, "ls", "/app"], capture_output=True).stdout.decode().split())
    def op(self, o, box, command, timeout_s):
        self.ops.append((o, box))
        sb = self.sb
        if o == "probe": l = sb.live_state(); return len(l), json.dumps(l)
        if o == "create": sb.create(box); return 0, ""
        if o == "exec": return sb.exec(box, command, "/app", int(timeout_s))
        if o == "diff": self.seen.append(self.cat()); return 0, json.dumps(sb.diff(box))
        if o == "adopt": return 0, json.dumps(sb.adopt(box))
        if o == "drop": return 0, json.dumps(sb.drop(box))
        return -1, "unknown"
    async def aop(self, o, box, command, timeout_s): return await asyncio.to_thread(self.op, o, box, command, timeout_s)
    def n(self, o): return sum(1 for x in self.ops if x[0] == o)
    def close(self):
        if self.sb: self.sb.close()

OPT = dict(workspace="/app", agents=1, memory_tools=False, max_tokens=700, max_turns=14, context_budget=0, run_timeout_s=30)
AF = dict(OPT, btf=True, adaptive_fork=True, thought_branches=3, btf_branches=3, btf_task_tokens=20000, btf_share=0.5, btf_rung_tokens=500, branch_isolation=True,
          branch_adopt_state=True, af_gap_turns=2)
T_REPEAT = "AF-MOCK-REPEAT: make sh /app/check.sh pass by writing the right value into out.txt."
T_EASY = "AF-MOCK-EASY: make sh /app/check.sh pass by writing the right value into out.txt."
T_SPLIT = "AF-MOCK-SPLIT: produce the two parts."
T_VERIFY = "AF-MOCK-VERIFY: write the right value into v.txt."
T_ASK = "AF-MOCK-ASKVERIFY: write the right value into v.txt."
def run(e, task, relay=True, **o):
    res, trace = run_session(BASE, task, e.execute, deadline_s=120, sandbox_op=e.op if relay and e.sb else None, **o)
    return res, trace
def af(res): return res.get("af") or {}
def wasted_min(fk): return sum(int(b["generated"] or 0) for b in fk.get("branches") or [])
def last_ledger():
    recs = _call(BASE, "GET", "/v1/ledger")
    recs = recs.get("sessions", recs) if isinstance(recs, dict) else recs
    return recs[-1]

try:
    for _ in range(200):
        try: urllib.request.urlopen(BASE + "/v1/models", timeout=2); break
        except Exception:
            if srv.poll() is not None: raise SystemExit("housho-serve-mock did not start: " + open(os.path.join(tmp, "server.log")).read()[-800:])
            time.sleep(0.3)
    stats = _call(BASE, "GET", "/v1/stats")
    check("adaptive_fork" in stats.get("session_features", []), "the server announces the option (a harness does not send it to a server that would ignore it)", stats.get("session_features"))

    # ---- off ----
    e = Env(); res, _ = run(e, T_REPEAT, **OPT)
    check(res["status"] == "max_turns" and res.get("btf_forks", 0) == 0 and not any(v for k, v in af(res).items() if k != "forks_why") and e.ops == [],
          "off: the same failing task without the option never forks, asks for no sandbox and moves no counter", (res["status"], af(res), e.ops))
    check(e.cat() == "alpha", "off: the agent's own (wrong) work is what the environment holds", e.cat())
    e.close()

    # ---- no trigger ----
    def ctx_forks():
        st = _call(BASE, "GET", "/v1/stats"); return (st.get("scheduler") or st).get("forks", st.get("forks"))
    f0 = ctx_forks()
    e = Env(); res, _ = run(e, T_EASY, **AF)
    check(f0 is not None and ctx_forks() == f0, "no trigger: the agent's state is not copied at all while no fork is due (the server's count of context forks does not move)", (f0, ctx_forks()))
    check(res["status"] == "done" and res["turns"] == 3 and e.cat() == "beta", "no trigger: a task that goes well is done by the single agent in its three turns", (res["status"], res["turns"], e.cat()))
    check(res.get("btf_forks", 0) == 0 and e.ops == [] and af(res).get("same_failure") == 0 and af(res).get("checks") == 0 and res.get("btf_plan_tokens", 0) == 0,
          "no trigger: no fork, no sandbox operation, no plan and no check were paid for", (res.get("btf_forks"), e.ops, af(res)))
    easy_gen = res["generated_tokens"]
    e.close()

    # ---- trigger: the same failure three times ----
    e = Env(); res, trace = run(e, T_REPEAT, **AF)
    a = af(res)
    check(res["status"] == "done" and e.cat() == "beta", "trigger: the task the single agent could not finish is finished after the fork", (res["status"], e.cat()))
    check(res.get("btf_forks") == 1 and a.get("same_failure") == 1 and a.get("forks_why") == "same_failure" and a.get("unknown_cause") == 0,
          "trigger: exactly one fork, made for the repeated identical failure (a harness signal, no judge call)", (res.get("btf_forks"), a))
    fails_before = [t for t in trace if t.get("command", "").startswith("sh /app/check.sh") and "sandbox" not in t]
    check(a.get("fail_seen") == 3 and a.get("max_same") == 3, "trigger: what the signal saw is recorded (failing commands, longest run of identical failures)", (a.get("fail_seen"), a.get("max_same")))
    check(len(fails_before) == 3 and all(t["exit_code"] == 1 for t in fails_before), "trigger: it fired after the third identical failure, not earlier", len(fails_before))
    log = res.get("btf_branch_log") or []
    hyps = [b.get("hypothesis") for b in log]
    check(len(log) == 3 and len(set(hyps)) == 3 and all(h for h in hyps), "branches: three, each with a DIFFERENT hypothesis and its check (never copies of one instruction)", hyps)
    boxes = sorted(b.get("sandbox") for b in log)
    check(boxes == [1, 2, 3] and e.n("create") == 3, "isolation: every branch has a sandbox of its own", (boxes, e.n("create")))
    in_box = {}
    for t in trace:
        if "sandbox" in t and "base64" in t.get("command", ""): in_box.setdefault(int(t["sandbox"]), []).append(t["command"])
    check(len(in_box) == 3 and len({v[0] for v in in_box.values()}) == 3, "isolation: the three branches wrote three different contents to the same path, each in its own sandbox", {k: len(v) for k, v in in_box.items()})
    check(e.seen and all(s == "alpha" for s in e.seen), "isolation: while the branches worked and when their changes were read, the environment still held the agent's own file", e.seen)
    adopted = [b for b in log if str(b.get("outcome", "")).startswith("adopted")]
    check(len(adopted) == 1 and res.get("btf_adopt_solved") == 1 and e.n("adopt") == 1 and res.get("branch_state_adopted") == 1,
          "adoption: ONE branch is adopted - its files become the environment and the agent continues in that branch's own inference state", (len(adopted), res.get("btf_adopt_solved"), e.n("adopt"), res.get("branch_state_adopted")))
    check(all(str(b.get("outcome", "")).startswith("findings") or b in adopted for b in log) and e.n("drop") == 3,
          "no merge of histories: the other branches return findings only and their sandboxes are dropped", [b.get("outcome") for b in log])
    check(a.get("early_stops") == 2, "pruning: when one attempt finished with its check passing, the two others were told to end at once", a.get("early_stops"))
    inh = [b.get("inherited") for b in log]
    check(all(i and i > 0 for i in inh) and len(set(inh)) == 1, "state: every branch starts from the agent's state at the fork point (inherited, not evaluated again)", inh)
    check(0 < res.get("btf_generated", 0) <= res.get("btf_cap", 0) and res.get("btf_cap") == 10000, "budget: the fork's generated tokens (plan, branches, findings) are inside its bound", (res.get("btf_generated"), res.get("btf_cap")))
    led = last_ledger(); num = ledger_numbers(led)
    tf = led.get("thought_fork") or {}
    check(tf.get("branches") == 3 and tf.get("generated_tokens", 0) > 0 and tf.get("fork_inherited_tokens", 0) > 0,
          "accounting: the session's ledger record has the branches, their generated tokens and what they inherited", tf)
    check(num["generated_tokens"] == res["generated_tokens"] and num["generated_tokens"] > easy_gen,
          "accounting: the ledger's generated tokens of the session (lead, plan, branches) equal the session's own total", (num["generated_tokens"], res["generated_tokens"]))
    check(not e.sb.ids, "cleanup: no sandbox is left", e.sb.ids)
    st = _call(BASE, "GET", "/v1/stats")
    live = (st.get("scheduler") or st).get("live_contexts", st.get("live_contexts"))
    check(live in (0, None) or live <= 1, "cleanup: no context of a branch is left on the server", live)
    e.close()

    # ---- cost: due but not affordable ----
    e = Env(); res, _ = run(e, T_REPEAT, **dict(AF, btf_share=0.01))
    a = af(res)
    check(res.get("btf_forks", 0) == 0 and a.get("due_not_forked", 0) >= 1 and res.get("btf_skipped_no_budget", 0) >= 1 and e.n("create") == 0 and res["status"] == "max_turns",
          "cost: a fork that is due but does not fit its budget is not made; it is counted and the agent goes on", (res.get("btf_forks"), a, res.get("btf_skipped_no_budget"), res["status"]))
    e.close()

    # ---- limits ----
    e = Env(); res, _ = run(e, T_REPEAT, **dict(AF, af_max_forks=0))
    check(res.get("btf_forks", 0) == 0 and e.ops == [] and af(res).get("same_failure") == 0, "limits: af_max_forks = 0 means no fork and no sandbox", (res.get("btf_forks"), e.ops))
    e.close()
    e = Env(sandboxes=False); res, _ = run(e, T_REPEAT, **AF)
    check(res.get("btf_forks", 0) == 0 and res.get("btf_skipped_no_isolation", 0) >= 1 and e.cat() == "alpha",
          "limits: without sandboxes there is no fork (branches are never run unisolated in the environment)", (res.get("btf_forks"), res.get("btf_skipped_no_isolation")))
    e.close()

    # ---- decompose, asked for by the agent ----
    e = Env(); res, trace = run(e, T_SPLIT, **AF)
    a = af(res); log = res.get("btf_branch_log") or []
    check(res.get("btf_forks") == 1 and a.get("decompose") == 1 and a.get("forks_why") == "decompose", "decompose: the agent's own `FORK: decompose` line makes the fork", a)
    check(a.get("plans_from_agent") == 1 and res.get("btf_plan_tokens") == 0, "decompose: the parts are taken from the agent's message; no plan is generated (no extra model call)", (a.get("plans_from_agent"), res.get("btf_plan_tokens")))
    check(len(log) == 2 and {b.get("hypothesis") for b in log} == {"write part one into the file a.txt", "write part two into the file b.txt"}, "decompose: one part per branch", [b.get("hypothesis") for b in log])
    check(res.get("btf_findings_only") == 1 and e.n("adopt") == 0,
          "decompose: no branch is adopted (two histories are never combined)", (res.get("btf_findings_only"), e.n("adopt")))
    check(all((b.get("patch_bytes") or 0) > 0 for b in log), "decompose: every part comes back to the agent as a patch", [b.get("patch_bytes") for b in log])
    check(e.ls() == ["c.txt", "check.sh"], "decompose: the environment holds only the agent's own work; applying patches is the agent's decision", e.ls())
    e.close()

    # ---- independent verification of the finished work ----
    e = Env(); res, trace = run(e, T_VERIFY, **dict(AF, af_verify=1))
    a = af(res)
    check(a.get("checks") == 1 and a.get("check_fail") == 1 and e.n("create") == 1 and e.n("drop") == 1 and e.n("adopt") == 0,
          "verify: the finished work is checked once, in a copy of the environment that is dropped afterwards", (a, e.ops[:4]))
    check(res["status"] == "done" and e.cat("/app/v.txt") == "beta", "verify: the stated failure came back to the agent and it repaired the work in its own state", (res["status"], e.cat("/app/v.txt")))
    led = last_ledger()
    roles = [b.get("role") for b in led.get("branches") or []]
    check("verifier" in roles and a.get("check_generated", 0) > 0 and a.get("check_prompt", 0) > 0,
          "verify: the checker is its own agent with an EMPTY context (it evaluates system prompt and request itself; nothing of the agent's state is inherited)", (roles, a.get("check_prompt")))
    check(res.get("btf_forks", 0) == 0 and res.get("btf_inherited", 0) == 0, "verify: no fork of the agent's state was made for it", (res.get("btf_forks"), res.get("btf_inherited")))
    read_in_box = [t for t in trace if "sandbox" in t and "v.txt" in t.get("command", "")]
    check(len(read_in_box) >= 1, "verify: the checker's commands ran in its sandbox", len(read_in_box))
    e.close()
    e = Env(sandboxes=False); res, _ = run(e, T_VERIFY, **dict(AF, af_verify=1))
    check(res["status"] == "done" and af(res).get("check_skipped") == 1 and af(res).get("checks") == 0 and e.cat("/app/v.txt") == "alpha",
          "verify: without a sandbox the check is not run (counted) and the session ends as the single agent would", (res["status"], af(res)))
    e.close()
    e = Env(); res, _ = run(e, T_VERIFY, **AF)
    check(af(res).get("checks") == 0 and e.ops == [] and e.cat("/app/v.txt") == "alpha", "verify: without af_verify (arm C) no check is started by the runtime", af(res))
    e.close()

    # ---- the agent asks for the check itself ----
    e = Env(); res, _ = run(e, T_ASK, **AF)
    a = af(res)
    check(a.get("verify_requested") == 1 and a.get("checks") == 1 and a.get("check_pass") == 1 and res["status"] == "done",
          "ask verify: the agent's own `FORK: verify` line gets it one independent check; a PASS ends the request", a)
    e.close()

    # ---- the path the GPU slots use: orchestrator arm A with the relay ----
    async def tts_run(task, cfg, opts):
        e = Env()
        t = Tts(BASE, task, e.aexecute, "/app", opts, cfg, sandbox_op=e.aop)
        result, trace, rec = await t.run()
        return e, result, rec
    e, result, rec = asyncio.run(tts_run(T_REPEAT, {"arm": "A", "wall_s": 120, "seed": 5}, dict(AF, af_verify=1, af_net_shared=True)))
    s0 = rec["sessions"][0]; fk = s0.get("fork") or {}
    check(result["status"] == "done" and e.cat() == "beta" and len(rec["sessions"]) == 1, "tts: arm A with the options is ONE session that forks inside itself", (result["status"], e.cat(), len(rec["sessions"])))
    check((fk.get("af") or {}).get("forks_why") == "same_failure" and (fk.get("btf") or {}).get("btf_forks") == 1 and len(fk.get("branches") or []) == 3,
          "tts: the trial record has the fork's reason, counts and branches (numbers and outcome kinds, no text)", json.dumps(fk)[:300])
    wasted = fk.get("wasted_generated")
    rb = (fk.get("roles") or {}).get("branch") or {}
    check(rb.get("agents") == 3 and rb.get("generated_tokens", 0) >= wasted_min(fk) and "wasted_gpu_s" in fk and all("gpu_row_share_s" in b for b in fk["branches"]),
          "tts: the branches' generated tokens and attributed GPU seconds are read per branch from the server's ledger", (rb, fk.get("wasted_gpu_s")))
    check(wasted is not None and 0 < wasted < s0["generated_tokens"] and sum(1 for b in fk["branches"] if b["adopted"]) == 1,
          "tts: generated tokens of the branches that were not adopted are recorded as such", (wasted, s0["generated_tokens"]))
    check((fk.get("af") or {}).get("checks") == 1 and "verifier" in (fk.get("roles") or {}) and "branch" in (fk.get("roles") or {}),
          "tts: the independent check of the adopted work ran and is in the record by role", (fk.get("af"), list((fk.get("roles") or {}).keys())))
    check(rec["budget"]["tokens_used"] == s0["generated_tokens"] and rec["totals"]["generated_tokens"] == s0["generated_tokens"],
          "tts: the trial's token account is the session's ledger total, branches and checker included", (rec["budget"]["tokens_used"], s0["generated_tokens"]))
    e.close()
    e, result, rec = asyncio.run(tts_run(T_REPEAT, {"arm": "A", "token_budget": 700, "seed": 5}, AF))
    s0 = rec["sessions"][0]
    check(s0["generated_tokens"] <= 700 + 64 and rec["budget"]["tokens_used"] <= 700 + 64,
          "tts: an equal-token budget bounds lead, plan and branches TOGETHER (the session's grant)", (s0["generated_tokens"], rec["budget"]))
    check(((s0.get("fork") or {}).get("btf") or {}).get("btf_cap", 350) <= 350, "tts: under a token budget the fork's bound is its share of that budget", (s0.get("fork") or {}).get("btf"))
    e.close()
finally:
    srv.terminate()
    for c in containers: subprocess.run(["docker", "rm", "-f", c], capture_output=True)
    left = subprocess.run(["docker", "ps", "--format", "{{.Names}}"], capture_output=True).stdout.decode().split()
print(f"\n{len(results) - len(fails)} of {len(results)} checks passed (server log and data: {tmp})")
if len(sys.argv) > 3: json.dump({"checks": results, "passed": len(results) - len(fails), "failed": len(fails)}, open(sys.argv[3], "w"), indent=1)
sys.exit(len(fails))
