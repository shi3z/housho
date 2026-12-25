#!/usr/bin/env python3
"""Test-time scaling on the REAL server and the REAL sandboxes, without a GPU.

    tests/tts_mock_e2e.py <housho-serve-mock> <muse model.gguf> [output.json]

housho-serve-mock is housho-serve on the scripted engine (the model file's tokenizer and chat format; replies from
tests/data/tts_mock_replies.json, chosen by the last matching text of the prompt). The task environment is a
throw-away container; attempts and verifiers run in branch sandboxes (benchmarks/harness/branch_sandbox.py: OverlayFS
copies of the container). Needs Docker. What it shows is plumbing, never the model's behaviour:

  options     `attempt_note` reaches the model after the request; `task_snapshot` makes the next session with the same
              request start from system prompt + request; without the options the server's counts are as before
  budget      the server stops a session at its token grant (at most 16 tokens over)
  arm B       two attempts that write DIFFERENT content to the SAME path, each in its own sandbox; each verifier
              reads its candidate in a copy of that sandbox (create --from) and sees that candidate's content; the
              verified one is merged into the container
  arm C       solver in the container, verifier in a copy, the failure reaches the second solver, second verdict PASS
  accounting  the record's sums are the sums of the server's ledger records of the trial's sessions
  arm F       the scout's report is a shared level: it reaches the model, the first attempt evaluates it once, the
              others start from its snapshot (the real scheduler's counts)
  arm H       root level -> group level -> worker on the real scheduler: a worker's sibling starts from the group's
              snapshot, which was made from the root's (a fork of a fork); with verification the verified group wins
  retry       after a FAIL of the arm's own verifier, a session in a copy of the chosen candidate repairs it; merged
  rebuttal    a critic session between the two, in a copy of its own; the retry is told the defects it confirmed

Exit status: number of failed checks."""
import asyncio, json, os, subprocess, sys, tempfile, time, urllib.request, uuid

W = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(W, "benchmarks", "harness"))
from housho_client import _call, run_session
from housho_tts import STRATEGIES, Tts, ledger_numbers
from branch_sandbox import Sandboxes

BIN, MODEL = sys.argv[1], sys.argv[2]
PORT = int(os.environ.get("PORT", 8197)); BASE = f"http://127.0.0.1:{PORT}"
IMAGE = os.environ.get("IMAGE", "python:3.12-slim")
TASK = "TTS-MOCK: write the result of the computation into out.txt in the working directory."
results, fails = [], []
def check(ok, what, detail=""):
    print(("PASS " if ok else "FAIL ") + what + (f"  [{detail}]" if detail and not ok else ""), flush=True)
    results.append({"check": what, "ok": bool(ok), "detail": str(detail)[:300]})
    if not ok: fails.append(what)

tmp = tempfile.mkdtemp(prefix="tts_e2e_", dir=os.environ.get("SERVE_TEST_TMP") or None)
env = dict(os.environ, HOUSHO_CHAT_DATE="2026-12-24", HOUSHO_MOCK_REPLIES=os.path.join(W, "tests", "data", "tts_mock_replies.json"), HOUSHO_MOCK_STEP_MS="2", HOUSHO_PREFIX_WAIT="1")
srv = subprocess.Popen([BIN, "--model", MODEL, "--seqs", "24", "--ctx-per-seq", "8192", "--snapshots", "12", "--port", str(PORT), "--data", os.path.join(tmp, "data")],
                       stdout=open(os.path.join(tmp, "server.log"), "w"), stderr=subprocess.STDOUT, env=env)
containers = []
def container():
    name = "housho-tts-" + uuid.uuid4().hex[:10]
    subprocess.run(["docker", "run", "-d", "--rm", "--name", name, "--network", "none", "--memory", "1g", "--cpus", "1", "--pids-limit", "256", IMAGE, "sh", "-c", "mkdir -p /app && sleep 1800"],
                   check=True, stdout=subprocess.DEVNULL)
    containers.append(name)
    def execute(command, timeout_s):
        r = subprocess.run(["docker", "exec", "-w", "/app", name, "bash", "-c", command], capture_output=True, timeout=timeout_s + 30)
        return r.returncode, (r.stdout + r.stderr).decode("utf-8", "replace")
    async def aexecute(command, timeout_s): return await asyncio.to_thread(execute, command, timeout_s)
    return name, execute, aexecute
def cat(name, path="/app/out.txt"):
    r = subprocess.run(["docker", "exec", name, "cat", path], capture_output=True)
    return r.stdout.decode().strip() if r.returncode == 0 else None

try:
    for _ in range(200):
        try: urllib.request.urlopen(BASE + "/v1/models", timeout=2); break
        except Exception:
            if srv.poll() is not None: raise SystemExit("housho-serve-mock did not start: " + open(os.path.join(tmp, "server.log")).read()[-800:])
            time.sleep(0.3)
    OPT = dict(workspace="/app", agents=1, memory_tools=False, max_tokens=700, max_turns=10, context_budget=0, run_timeout_s=30)

    # ---- the two session options ----
    name, execute, aexecute = container()
    def one(**o):
        res, trace = run_session(BASE, TASK, execute, deadline_s=120, **dict(OPT, **o))
        return res, cat(name)
    a, out_a = one()                                    # the server's first session: nothing parked yet
    b, out_b = one()                                    # options off: starts from the system prompt's snapshot, as always
    n_sys = b["lead_cached_tokens"]
    total = lambda r: r["lead_prompt_tokens"]           # prompt tokens of the session, evaluated or taken from a snapshot
    check(a["status"] == b["status"] == "done" and out_a == out_b == "alpha" and a["lead_cached_tokens"] == 0 and n_sys > 100 and total(a) == total(b),
          "options off: two sessions of one request see the same prompt; the second starts from the system prompt's snapshot only", (a["lead_cached_tokens"], n_sys, total(a), total(b)))
    c, _ = one(task_snapshot=True)
    check(c["lead_cached_tokens"] == n_sys and total(c) == total(b), "task_snapshot: the first such session still evaluates the request (and parks a snapshot after it); the prompt is unchanged", c["lead_cached_tokens"])
    d, out_d = one(task_snapshot=True, attempt_note="[Runtime: " + STRATEGIES[1] + "]")
    n_task = d["lead_cached_tokens"] - n_sys
    check(n_task > 5 and d["status"] == "done", "task_snapshot: the next session with the same request starts after the request (system prompt + request from the snapshot)", (n_sys, d["lead_cached_tokens"]))
    check(out_d == "beta", "attempt_note: the note is in the model's context, after the request (the scripted reply to the note, not to the request, was given)", out_d)
    e, out_e = one(task_snapshot=True)
    check(e["lead_cached_tokens"] == n_sys + n_task and out_e == "alpha" and total(e) == total(b), "without a note the session is the plain one, starting from the request's snapshot", (e["lead_cached_tokens"], out_e))
    f, _ = one(token_budget=30)
    check(f["status"] == "budget" and 0 < f["generated_tokens"] <= 30 + 16, "token budget: the server stops the session at its grant (at most 16 tokens over)", (f["status"], f["generated_tokens"]))

    # ---- arm B on real sandboxes ----
    def trial(cfg):
        name, execute, aexecute = container()
        async def make(): return await asyncio.to_thread(Sandboxes, name, "shared")
        t = Tts(BASE, TASK, aexecute, "/app", OPT, dict(dict(wall_s=150, poll_s=2, seed=5), **cfg), make_sandboxes=make)
        res, trace, rec = asyncio.run(t.run())
        return rec, res, name
    rec, res, name = trial(dict(arm="B", k=2, strategies=True))
    ss = {s["role"] + str(s["n"]): s for s in rec["sessions"]}
    if os.environ.get("TTS_DEBUG"): print(json.dumps(rec, indent=1)[:6000])
    cands = {x["n"]: x for x in rec["selection"]["candidates"]}
    check(rec["fallback"] is None and [ss[k]["status"] for k in ("attempt1", "attempt2", "verifier1", "verifier2")] == ["done"] * 4, "B: two attempts and two verifiers ran to their end in sandboxes", {k: v["status"] for k, v in ss.items()})
    check(cands[1]["changes"] == cands[2]["changes"] == ["/app/out.txt"] and cands[1]["signature"] != cands[2]["signature"], "B isolation: both attempts changed the same path, with different content", cands)
    check((cands[1]["verdict"], cands[2]["verdict"]) == ("FAIL", "PASS"), "B: each verifier, in a copy of its candidate's sandbox, read that candidate's content (alpha: FAIL, beta: PASS)", (cands[1].get("verdict"), cands[2].get("verdict")))
    check(rec["selection"]["chosen"] == 2 and cat(name) == "beta" and res["status"] == "done", "B: the verified candidate is merged into the container", (rec["selection"]["chosen"], cat(name)))
    ops = [(o["op"], o["ok"]) for o in rec["sandbox_ops"]]
    check(all(ok for _, ok in ops) and [o for o, _ in ops].count("create") == 4 and ("adopt", True) in ops, "B: sandbox operations all succeeded (4 created: 2 attempts, 2 copies)", ops)
    left = subprocess.run(["docker", "ps", "-q", "--filter", f"name=housho-sbx-{name[:0]}"], capture_output=True).stdout.decode().split()
    helpers = subprocess.run(["docker", "ps", "--format", "{{.Names}}", "--filter", "name=housho-sbx-"], capture_output=True).stdout.decode().split()
    cid = subprocess.run(["docker", "inspect", "-f", "{{.Id}}", name], capture_output=True).stdout.decode().strip()[:12]
    check(not [h for h in helpers if cid in h], "B: the sandbox helper of the trial is gone", helpers)
    led = [ledger_numbers(_call(BASE, "GET", f"/v1/ledger/{s['sid']}")) for s in rec["sessions"]]
    tot = rec["totals"]
    check(all(tot[k] == sum(l[k] for l in led) for k in ("generated_tokens", "prompt_rows", "cached_tokens", "rows")) and abs(tot["gpu_row_share_s"] - sum(l["gpu_row_share_s"] for l in led)) < 1e-5
          and tot["generated_tokens"] > 0 and tot["rows"] > 0, "accounting: the record's sums are the server's ledger records of the four sessions", tot)
    check(tot["attempts"] == 2 and tot["verification_rounds"] == 2 and tot["sessions"] == 4 and rec["by_role"]["attempt"]["generated_tokens"] + rec["by_role"]["verifier"]["generated_tokens"] == tot["generated_tokens"],
          "accounting: attempts, verification rounds and per-role sums")
    shared = sorted(s["cached_tokens"] for s in rec["sessions"])
    check(all(x >= n_sys + n_task for x in shared), "B: every session of the trial started from the snapshot of system prompt + request", (shared, n_sys, n_task))
    vn = [s for s in rec["sessions"] if s["role"] == "verifier"]
    check(all(s["prompt_rows"] > 0 and s["note_chars"] > 500 for s in vn) and all(s["note_chars"] == 0 for s in rec["sessions"] if s["role"] + str(s["n"]) == "attempt1"), "B: a verifier evaluates only its note; attempt 1 has none")

    # ---- a verifier's check suite carried to clean copies of other candidates (real sandboxes) ----
    name, execute, aexecute = container()
    sb = Sandboxes(name, "shared")
    try:
        t = Tts(BASE, TASK, aexecute, "/app", OPT, dict(arm="B", wall_s=100))
        t.sb, t.next_box = sb, 4
        for k in (1, 2, 3): sb.create(k)
        sb.exec(1, "echo beta > /app/out.txt", "/app"); sb.exec(2, "echo alpha > /app/out.txt", "/app")
        sb.exec(3, "mkdir -p /tmp/tts_checks && printf '#!/bin/bash\\ngrep -qx beta out.txt\\n' > /tmp/tts_checks/run.sh", "/app")
        r1, r2, r3 = (asyncio.run(t._run_suite(3, k)) for k in (1, 2, 3))
        none = asyncio.run(t._run_suite(1, 2))
        check((r1, r2) == (0, 1) and r3 not in (0, None) and none is None, "cross check: a suite passes on the right candidate, fails on the wrong one, and a verifier without a suite gives no evidence", (r1, r2, r3, none))
        check(sb.exec(1, "ls /tmp/tts_checks 2>&1; cat /app/out.txt", "/app")[1].strip().endswith("beta") and sb.exec(1, "test -e /tmp/tts_checks", "/app")[0] != 0 and sorted(sb.ids) == [1, 2, 3],
              "cross check: suites run in throw-away copies; the candidates are not touched and no copy is left", sorted(sb.ids))
    finally:
        sb.close()

    # ---- arm C ----
    rec, res, name = trial(dict(arm="C", rounds=2, min_attempt_s=1))
    order = [s["role"] + str(s["n"]) + ":" + s["status"] for s in rec["sessions"]]
    check(order == ["solver1:done", "verifier1:done", "solver2:done", "verifier2:done"] and [r["verdict"] for r in rec["selection"]["rounds"]] == ["FAIL", "PASS"],
          "C: solver, verifier FAIL, solver with the failure, verifier PASS", order)
    check(cat(name) == "beta" and [s["sandbox"] for s in rec["sessions"]] == [None, 1, None, 2] and "out.txt holds alpha" in " ".join(rec["selection"]["rounds"][0]["failures"]),
          "C: solvers worked in the container, verifiers in copies; the concrete failure was carried to the second solver", cat(name))

    # ---- arm F: one shared level ----
    c0 = n_sys + n_task
    rec, res, name = trial(dict(arm="F", k=3, select="self"))
    ss = {s["role"] + str(s["n"]): s for s in rec["sessions"]}
    ca = [ss[f"attempt{n}"]["cached_tokens"] for n in (1, 2, 3)]
    r_lvl = ca[1] - c0
    check(rec["fallback"] is None and rec["tree"]["root"] == "report" and all(ss[k]["status"] == "done" for k in ss) and cat(name) == "gamma",
          "F: the scout's report reaches every attempt as a shared level (the scripted reply to the report, not to the bare request, was given) and the merged work is an attempt's", (rec["tree"], cat(name)))
    check(ss["scout1"]["cached_tokens"] == c0 and ca[0] == c0 and ca[1] == ca[2] and r_lvl > 20,
          "F: on the real scheduler the first attempt evaluates the shared level once, from the request's snapshot; its siblings start from the level's snapshot", (c0, ca))
    check(ss["attempt2"]["prompt_rows"] < ss["attempt1"]["prompt_rows"] and [s["shared_levels"] for s in rec["sessions"]] == [0, 1, 1, 1], "F: the siblings evaluate fewer prompt rows than the first attempt",
          [s["prompt_rows"] for s in rec["sessions"]])

    # ---- arm H: root level -> group level -> workers, with verification ----
    rec, res, name = trial(dict(arm="H", k=4, groups=2, select="verify", retry=1, attempt_share=0.5, verify_share=0.2, retry_share=0.2))
    ss = {s["role"] + str(s["n"]): s for s in rec["sessions"]}
    cw = [ss[f"attempt{n}"]["cached_tokens"] for n in (1, 2, 3, 4)]
    g1, g2 = cw[1] - cw[0], cw[3] - cw[2]
    check(rec["fallback"] is None and [g["plan"] for g in rec["tree"]["groups"]] == [True, True] and ss["lead1"]["cached_tokens"] == ss["lead2"]["cached_tokens"] == c0 + r_lvl,
          "H: both leads start from the root level (parked since the F trial: same task, same report)", (ss["lead1"]["cached_tokens"], c0 + r_lvl))
    check(cw[0] == cw[2] == c0 + r_lvl and g1 > 5 and g2 > 5 and g1 != g2,
          "H: a fork of a fork on the real scheduler - the first worker of each group starts from the root's snapshot and makes the group's; its sibling starts from the group's (the two groups' levels differ)", (c0, r_lvl, cw))
    cands = {x["n"]: x for x in rec["selection"]["candidates"]}
    check(cands[1]["signature"] == cands[2]["signature"] != cands[3]["signature"] == cands[4]["signature"] and (cands[1].get("verdict") or cands[2].get("verdict")) == "PASS"
          and rec["selection"]["chosen"] in (1, 2) and cat(name) == "beta" and rec["selection"]["retries"] == [] and rec["totals"]["retries"] == 0,
          "H: the workers of a group followed THEIR group's plan (group 1: beta, group 2: alpha); the independently verified group's candidate is merged; no retry after a PASS", (rec["selection"]["chosen"], cat(name)))
    led = [ledger_numbers(_call(BASE, "GET", f"/v1/ledger/{s['sid']}")) for s in rec["sessions"] if s["sid"]]
    check(all(rec["totals"][k] == sum(l[k] for l in led) for k in ("generated_tokens", "prompt_rows", "cached_tokens", "rows")) and rec["totals"]["sessions"] == len(led) >= 9,
          "accounting (H): scout, leads, workers and verifiers add up to the server's ledger records", rec["totals"])

    # ---- retry after the arm's own verifier said FAIL ----
    rec, res, name = trial(dict(arm="B", k=2, select="verify", retry=1, attempt_share=0.5, verify_share=0.2, retry_share=0.2))
    ss = {s["role"] + str(s["n"]): s for s in rec["sessions"]}
    check(rec["selection"]["chosen_verdict"] == "FAIL" and rec["selection"]["retries"] == [{"n": 1, "status": "done", "failures_given": 1, "merged": True}] and cat(name) == "beta"
          and rec["final_session"] == "retry1" and ss["retry1"]["sandbox"] not in (ss["attempt1"]["sandbox"], ss["attempt2"]["sandbox"]),
          "retry: both attempts wrote alpha, the verifier said FAIL with the failure, a further session in a COPY of the chosen candidate repaired it, and the repaired copy is in the container", (rec["selection"].get("retries"), cat(name)))

    # ---- the critic between verification and retry ----
    rec, res, name = trial(dict(arm="B", k=2, select="verify", retry=1, rebut=True, attempt_share=0.4, verify_share=0.15, rebut_share=0.15, retry_share=0.2))
    ss = {s["role"] + str(s["n"]): s for s in rec["sessions"]}
    check(rec["selection"]["rebuttal"] == {"verifier_verdict": "FAIL", "result": "DEFECTS", "defects": 1, "overruled_verifier": False} and ss["critic1"]["status"] == "done"
          and ss["critic1"]["sandbox"] not in (ss["attempt1"]["sandbox"], ss["attempt2"]["sandbox"], ss["retry1"]["sandbox"]) and rec["selection"]["retries"][0]["merged"] and cat(name) == "beta",
          "rebuttal: a critic session in its own copy of the chosen candidate confirms the defect; the retry is told it and the repaired copy is merged", (rec["selection"].get("rebuttal"), cat(name)))
finally:
    srv.terminate()
    try: srv.wait(timeout=20)
    except Exception: srv.kill()
    for n in containers: subprocess.run(["docker", "kill", n], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

print(f"\n{len(results) - len(fails)} of {len(results)} checks passed (server log and data: {tmp})")
if len(sys.argv) > 3: json.dump({"image": IMAGE, "checks": results, "passed": len(results) - len(fails), "failed": len(fails)}, open(sys.argv[3], "w"), indent=1)
sys.exit(len(fails))
