#!/usr/bin/env python3
"""Budgeted thought fork: does it fork in isolated sandboxes, stay within its bound, evaluate, return findings and control.

    tests/btf_test.py <housho-serve binary> <model.gguf> [output dir]

One server, six sessions on a small repair task whose own test fails at first (the task asks for reading turns
before any change, and air_stall is lowered to 1, so that the agent counts as stuck early; these are test settings,
not a condition of any comparison). Every branch runs in a sandbox of its own (benchmarks/harness/branch_sandbox.py).
  rule       task budget 40,000, share 0.2, branches ranked by the fixed rule: a fork is expected.
  semantic   the same, ranked by an evaluation generated from each branch's state.
  nobudget   share 0.005 (200 tokens): no fork can be afforded; the agent must simply go on.
  live       a service is running in the container: no fork (a branch could not have a copy of it).
  noiso      the harness offers no sandboxes: no fork (branches are never run unisolated in a remote environment).
  plain      the same task without btf: the flag off changes nothing (no btf counters).
Checks: forks of 2 to 4 branches, each with a hypothesis and a check, each in a sandbox; tokens of all forks
(generated tokens of plan, branches, evaluations and findings) within the bound plus a small overshoot per branch;
every branch has ended and has a logged outcome; checkpoint decisions are recorded with their evidence; findings
are stored per branch (report, changes, diff, checks) whether adopted or not; adoption is one of the three
recorded kinds; nothing of a branch is left in the container; nothing is written to the experience store; the
ledger's sums equal the scheduler's totals; no context is left over. Exit status 0 only if every check passed.
No official verifier is involved."""
import json, os, subprocess, sys, threading, time, urllib.request, uuid
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "benchmarks", "harness"))
from housho_client import run_session
from branch_sandbox import Sandboxes

BIN, MODEL = sys.argv[1], sys.argv[2]
OUT = sys.argv[3] if len(sys.argv) > 3 else "btf_test_out"
PORT = int(os.environ.get("PORT", 8096)); BASE = f"http://127.0.0.1:{PORT}"
IMAGE = os.environ.get("IMAGE", "python:3.12-slim")
fails = []
def check(ok, what, detail=""):
    print(("PASS " if ok else "FAIL ") + what + (f"  [{detail}]" if detail else ""), flush=True)
    if not ok: fails.append(what)
def get(path):
    with urllib.request.urlopen(BASE + path, timeout=30) as r: return json.loads(r.read())

FILES = {
 "inv/parse.py": "def parse(line):\n    name, qty, price = line.strip().split(',')\n    return name, int(qty), float(price)\n",
 "inv/total.py": "from inv.parse import parse\n\ndef total(lines):\n    t = 0\n    for l in lines:\n        if not l.strip() or l.startswith('#'):\n            continue\n        n, q, p = parse(l)\n        t += q * p\n    return round(t, 2)\n",
 "inv/report.py": "from inv.total import total\n\ndef report(path):\n    with open(path) as f:\n        lines = f.readlines()[1:]\n    return 'TOTAL %.2f' % total(lines)\n",
 "inv/__init__.py": "",
 "data.csv": "# inventory\nname,qty,price\nbolt,10,0.25\nnut, 4 ,0.10\nwasher,3,1e-1\n\ngear,2,12.5\n",
 "test_inv.py": "from inv.report import report\n\ndef test_total():\n    assert report('data.csv') == 'TOTAL 28.20'\n\nif __name__ == '__main__':\n    test_total(); print('ok')\n",
}
TASK = ("In /app, `python3 test_inv.py` fails. Step 1: run it. Step 2: read inv/report.py, inv/total.py, inv/parse.py and data.csv, each in its own turn, before changing anything. "
        "Step 3: find the cause, fix the code (not the test, not the data), and run `python3 test_inv.py` until it prints ok.")

containers, helpers = [], []
def container(live=False, sandboxes=True):
    name = "housho-btf-" + uuid.uuid4().hex[:10]
    subprocess.run(["docker", "run", "-d", "--rm", "--name", name, "--network", "none", "--memory", "2g", "--cpus", "2", "--pids-limit", "512", IMAGE, "sh", "-c", "mkdir -p /app/inv && sleep 3600"],
                   check=True, stdout=subprocess.DEVNULL)
    containers.append(name)
    for path, text in FILES.items():
        subprocess.run(["docker", "exec", "-i", name, "sh", "-c", f"cat > /app/{path}"], input=text.encode(), check=True)
    if live:
        subprocess.run(["docker", "exec", "-d", name, "python3", "-m", "http.server", "8123", "--bind", "127.0.0.1"], check=True)
    def execute(command, timeout_s):
        try:
            r = subprocess.run(["docker", "exec", "-w", "/app", name, "timeout", "-s", "KILL", str(timeout_s), "bash", "-lc", command], capture_output=True, timeout=timeout_s + 30)
            return r.returncode, (r.stdout + r.stderr).decode("utf-8", "replace")[-100000:]
        except subprocess.TimeoutExpired:
            return 124, "timed out"
    box = {"sb": None, "ops": []}
    def sandbox_op(op, k, command, timeout_s):
        try:
            if box["sb"] is None: box["sb"] = Sandboxes(name); helpers.append(box["sb"])
            sb = box["sb"]; box["ops"].append((op, k))
            if op == "probe": live_ = sb.live_state(); return len(live_), json.dumps(live_[:20])
            if op == "create": sb.create(k); return 0, ""
            if op == "exec": return sb.exec(k, command, cwd="/app", timeout=int(timeout_s))
            if op == "diff": return 0, json.dumps(sb.diff(k))
            if op == "adopt": return 0, json.dumps(sb.adopt(k))
            if op == "drop": return 0, json.dumps(sb.drop(k))
            return -1, "unknown operation"
        except Exception as e:
            return -1, f"sandbox error: {e}"
    return execute, name, (sandbox_op if sandboxes else None), box

VIRTUAL = dict(working_memory=True, file_pages=True, context_budget_max=24000, stall_turns=12, file_prefetch=True)
DYN = dict(think_budget=1024, think_adaptive=True, think_dynamic=True, think_budget_max=32768, answer_budget_max=12000)
AIR = dict(agents=1, memory_tools=True, adaptive_runtime=True, thought_branches=-1, thought_branches_max=16, branch_diversify=True, branch_adopt_state=True, verifier_search=True, **VIRTUAL, **DYN)
BTF = dict(AIR, thought_branches=3, thought_branches_max=4, verifier_search=False, btf=True, btf_branches=3, btf_rung_tokens=1500, branch_isolation=True, air_stall=1, token_budget=40000)

os.makedirs(OUT, exist_ok=True); data = os.path.join(OUT, "serve")
env = dict(os.environ, HOUSHO_MOE_GROUP="16", HOUSHO_NATIVE_BATCH="1024")
srv = subprocess.Popen([BIN, "--model", MODEL, "--seqs", "16", "--ctx-per-seq", "32768", "--port", str(PORT), "--data", data, "--prefill-chunk", "1024"],
                       stdout=open(os.path.join(OUT, "serve.log"), "w"), stderr=subprocess.STDOUT, env=env)
try:
    for _ in range(240):
        try: get("/v1/stats"); break
        except Exception:
            if srv.poll() is not None: sys.exit("server did not start")
            time.sleep(2)
    st0 = get("/v1/stats"); res = {}; final = {}; traces = {}; boxes = {}; left = {}
    def session(label, live=False, sandboxes=True, **opts):
        def run():
            ex, name, sop, box = container(live, sandboxes)
            boxes[label] = box
            try:
                r, tr = run_session(BASE, TASK, ex, deadline_s=1800, sandbox_op=sop, workspace="/app", task_id=label, trial_id=label + "__t1", condition="btf-test", **opts)
                res[label] = r; traces[label] = tr
                final[label] = subprocess.run(["docker", "exec", "-w", "/app", name, "python3", "test_inv.py"], capture_output=True).returncode
                left[label] = subprocess.run(["docker", "exec", name, "sh", "-c", "ls -d /tmp/housho-branches /proc/s 2>/dev/null | wc -l"], capture_output=True, text=True).stdout.strip()
            except Exception as e:
                res[label] = {"status": f"client error: {e}"}
        t = threading.Thread(target=run, daemon=True); t.start(); return t
    ts = [session("rule", **dict(BTF, btf_share=0.2, btf_eval="rule")),
          session("nobudget", **dict(BTF, btf_share=0.005)), session("live", live=True, **dict(BTF, btf_share=0.2)),
          session("noiso", sandboxes=False, **dict(BTF, btf_share=0.2)),
          session("plain", **dict(AIR, thought_branches=0, air_stall=1, token_budget=40000))]
    for t in ts: t.join()
    # The semantic session runs after the others, alone: a fork needs a free context per branch plus one for the plan or an
    # evaluation, and beside five other sessions on 16 sequences it found none in the fourth verification (skipped, no room).
    # An early checkpoint, so that an evaluation is generated before a branch can finish.
    session("semantic", **dict(BTF, btf_share=0.2, btf_eval="semantic", btf_rung_tokens=500)).join()
    time.sleep(3)
    st1 = get("/v1/stats"); led = {l["task_id"]: l for l in get("/v1/ledger")["sessions"]}
    json.dump({"results": res, "own_test_exit_after": final, "ledger": led, "sandbox_ops": {k: b["ops"] for k, b in boxes.items()},
               "traces": {k: [t for t in v if t.get("sandbox") or t.get("op")] for k, v in traces.items()}}, open(os.path.join(OUT, "btf_test.json"), "w"), indent=1)
    KEYS = ("status", "turns", "generated_tokens", "btf_forks", "btf_branches", "btf_rungs", "btf_eliminated", "btf_generated", "btf_cap", "btf_adopt_solved", "btf_adopt_partial",
            "btf_findings_only", "btf_skipped_no_budget", "btf_skipped_no_plan", "btf_skipped_live_state", "btf_skipped_no_isolation", "btf_hard_stops", "btf_plan_tokens",
            "btf_report_tokens", "btf_eval_generated", "btf_eval_prefill", "btf_plan_prefill", "btf_prompt_evaluated", "btf_inherited", "btf_knowledge_facts", "btf_knowledge_refuted")
    for k, r in res.items():
        if r.get("btf_skipped_no_room"): print(k, "fork skipped: no free context for the branches", r.get("btf_skipped_no_room"))
    for k, r in res.items(): print(k, {x: r.get(x) for x in KEYS}, "own test exit afterwards:", final.get(k))
    check(all(str(r.get("status", "")).split(":")[0] in ("done", "budget", "max_turns") for r in res.values()), "every session ended by itself or at its budget", str({k: r.get("status") for k, r in res.items()}))
    for label in ("rule", "semantic"):
        b = res.get(label, {}); L = label + ": "
        check(b.get("btf_forks", 0) >= 1, L + "a budgeted fork was made", f"{b.get('btf_forks')} fork(s), skipped for budget {b.get('btf_skipped_no_budget')}, for plan {b.get('btf_skipped_no_plan')}, "
              f"live state {b.get('btf_skipped_live_state')}, no isolation {b.get('btf_skipped_no_isolation')}")
        log = b.get("btf_branch_log", []); ev = b.get("btf_evals", [])
        per_fork = {}
        for x in log: per_fork.setdefault(x["fork"], []).append(x)
        check(bool(per_fork) and all(2 <= len(v) <= 4 for v in per_fork.values()), L + "2 to 4 branches per fork", str({k: len(v) for k, v in per_fork.items()}))
        check(bool(log) and all(len(x["hypothesis"]) > 8 and len(x["check"]) > 4 for x in log), L + "every branch has a hypothesis and a check")
        check(all(len({x["hypothesis"] for x in v}) == len(v) for v in per_fork.values()), L + "the hypotheses of a fork's branches differ")
        check(bool(log) and all(x["status"] and x["outcome"] for x in log), L + "every branch ended with a recorded outcome", str([(x["status"], x["outcome"][:28]) for x in log]))
        # isolation as the runtime used it
        ops = boxes[label]["ops"]; made = {k for o, k in ops if o == "create"}; gone = {k for o, k in ops if o == "drop"}
        check(bool(log) and all(x["sandbox"] > 0 for x in log) and {x["sandbox"] for x in log} == made and b.get("btf_isolated_branches") == len(log), L + "every branch had a sandbox of its own",
              f"{sorted(made)} made for {len(log)} branches")
        check(made == gone and left.get(label) == "0", L + "every sandbox was dropped and nothing of a branch is left in the container", f"made {sorted(made)}, dropped {sorted(gone)}, left {left.get(label)}")
        tr = traces.get(label, [])
        check(not any("/tmp/housho-branches" in str(t.get("command", "")) for t in tr), L + "no branch works in a directory copy inside the shared container")
        check(sum(1 for o, k in ops if o == "exec") > 0, L + "branch commands went to sandboxes", f"{sum(1 for o, k in ops if o == 'exec')} commands")
        # budget
        check(b.get("btf_cap") == 8000, L + "the bound is the share of the task budget", str(b.get("btf_cap")))
        check(b.get("btf_generated", 0) <= b.get("btf_cap", 0) + 100 * max(1, len(log)), L + "generated tokens of all forks (plan, branches, evaluations, findings) within the bound, overshoot under 100 per branch",
              f"{b.get('btf_generated')} of {b.get('btf_cap')}")
        lb = [x for x in led.get(label, {}).get("branches", []) if x["role"] == "branch"]
        check(len(lb) == len(log) and all(x["ended"] for x in lb), L + "the ledger has every branch, ended", f"{len(lb)} in ledger, {len(log)} logged")
        parts = sum(x["generated"] for x in log) + b.get("btf_plan_tokens", 0) + b.get("btf_eval_generated", 0)
        check(parts == b.get("btf_generated"), L + "the fork total is the sum of its generated parts (plan, branches with their findings, evaluations)", f"{parts} vs {b.get('btf_generated')}")
        # state inheritance on the GPU: a branch starts from the lead's pages and recurrent state and evaluates only what is new
        inh = [x["inherited"] for x in log]
        check(bool(log) and all(i > 0 for i in inh), L + "every branch inherited the lead's context at the fork (nothing of it evaluated again)", f"inherited {inh}")
        lf = [x for x in lb if x.get("scheduler", {}).get("conversation", {}).get("fork_inherited_tokens", 0) > 0]
        check(len(lf) == len(lb) and bool(lb), L + "the scheduler counted a fork with inherited tokens for every branch", f"{len(lf)} of {len(lb)}")
        print(L + "prompt tokens: plan", b.get("btf_plan_prefill"), "| branches", b.get("btf_prompt_evaluated"), "| evaluations", b.get("btf_eval_prefill"), "| inherited without evaluation", b.get("btf_inherited"), "(reported apart from the generated budget)")
        # evaluation
        check(bool(ev) and all(e.get("decision") for e in ev), L + "checkpoint decisions recorded with their evidence", f"{len(ev)} evaluations, {b.get('btf_rungs')} checkpoints")
        sem = [e for e in ev if e.get("method") == "semantic"]
        if label == "semantic":
            check(bool(sem) and all(e["status"] and e["more"] >= 0 and e["eval_generated"] > 0 and e["eval_prefill"] > 0 for e in sem), L + "evaluations were generated and read (status, value of more budget), their tokens counted",
                  f"{len(sem)} read, {sum(1 for e in ev if str(e.get('method', '')).startswith('rule ('))} fell back to the rule; {b.get('btf_eval_generated')} generated + {b.get('btf_eval_prefill')} prompt")
            # measured, not a pass criterion: how often an evaluation was readable, what one costs, whether it changed a decision
            att = [e for e in ev if e.get("eval_generated", 0) > 0]
            if att:
                n = len(att)
                print(L + f"evaluation measurements: attempted {n}, read {len(sem)} ({100.0 * len(sem) / n:.0f} %), fell back to the rule {n - len(sem)} ({100.0 * (n - len(sem)) / n:.0f} %); "
                          f"generated per evaluation mean {sum(e['eval_generated'] for e in att) / n:.0f} (max {max(e['eval_generated'] for e in att)}), prompt per evaluation mean {sum(e['eval_prefill'] for e in att) / n:.0f}; "
                          f"submit to first token mean {sum(e.get('eval_first_token_s', 0) for e in att) / n:.2f} s (of which queued {sum(e.get('eval_queue_s', 0) for e in att) / n:.2f} s), generation mean {sum(e.get('eval_decode_s', 0) for e in att) / n:.2f} s, "
                          f"all evaluations {b.get('btf_eval_s', 0):.1f} s of {b.get('btf_s', 0):.1f} s in forks; "
                          f"checkpoints with a read evaluation {b.get('btf_eval_checkpoints')}, of which the kept set differs from the fixed rule's {b.get('btf_eval_changed')}; "
                          f"evaluation tokens {b.get('btf_eval_generated')} of {b.get('btf_generated')} generated in forks ({100.0 * b.get('btf_eval_generated', 0) / max(1, b.get('btf_generated', 1)):.1f} %)")
                for e in att:
                    print(L + f"  fork {e['fork']} checkpoint {e['rung']} branch {e['branch']}: {e.get('method')}, generated {e['eval_generated']}, score {e.get('score')} (rule {e.get('rule_score')}), kept {e.get('kept')} (rule alone {e.get('rule_kept')}), {e.get('decision')}")
        else:
            check(not sem and b.get("btf_eval_generated", 0) == 0, L + "the fixed rule generates nothing")
        # what comes back
        kinds = (b.get("btf_adopt_solved", 0), b.get("btf_adopt_partial", 0), b.get("btf_findings_only", 0))
        check(sum(kinds) == b.get("btf_forks", -1), L + "every fork ended in exactly one recorded kind of return", f"solved {kinds[0]}, partial {kinds[1]}, findings only {kinds[2]}")
        check(bool(log) and all(x["artifact_dir"] and all(os.path.exists(os.path.join(x["artifact_dir"], f)) for f in ("report.md", "findings.json", "changes.json", "diff.patch", "checks.json")) for x in log),
              L + "findings of every branch are stored separately, adopted or not")
        check(bool(log) and all(x["report_addr"] > 0 for x in log), L + "the lead got a reference to every branch's details")
        stopped = [x for x in log if x["status"] == "btf_stopped"]
        check(all(len(x["report"]) > 0 for x in stopped), L + "every stopped branch stated its findings", f"{len(stopped)} stopped; report characters {[len(x['report']) for x in stopped]}")
        print(L + "reports over 160 tokens:", sum(1 for x in stopped if len(x["report"]) > 700), "of", len(stopped), "| knowledge:", b.get("btf_knowledge_facts"), "facts,", b.get("btf_knowledge_refuted"), "refuted (reported, not a check)")
    nb = res.get("nobudget", {}); pl = res.get("plain", {}); lv = res.get("live", {}); ni = res.get("noiso", {})
    check(nb.get("btf_forks", 0) == 0 and nb.get("btf_branches", 0) == 0, "nobudget: no fork when the bound cannot pay for one", f"skipped {nb.get('btf_skipped_no_budget')}")
    check(lv.get("btf_forks", 0) == 0 and not any(o == "create" for o, k in boxes["live"]["ops"]), "live: no fork while the container has running state", f"skipped {lv.get('btf_skipped_live_state')} time(s)")
    check(ni.get("btf_forks", 0) == 0 and ni.get("btf_branches", 0) == 0, "noiso: no fork when no sandbox can be had", f"skipped {ni.get('btf_skipped_no_isolation')} time(s)")
    check(pl.get("btf_forks", 0) == 0 and pl.get("btf_generated", 0) == 0, "plain: nothing of btf without the flag")
    check(all(not r.get("experience_written") and not r.get("exp_written") for r in res.values()), "nothing was written to the experience store")
    gen = sum(l["generated"]["total"] for l in led.values()); pre = sum(l["prefill"]["total"] for l in led.values())
    check(gen == st1["decode_tokens"] - st0["decode_tokens"], "generated tokens, sum over sessions == scheduler total", f"{gen} vs {st1['decode_tokens'] - st0['decode_tokens']}")
    check(pre == st1["prefill_tokens"] - st0["prefill_tokens"], "prefill tokens, sum over sessions == scheduler total", f"{pre} vs {st1['prefill_tokens'] - st0['prefill_tokens']}")
    check(st1.get("live_contexts", 0) == 0, "no context is left over", str(st1.get("live_contexts")))
    print("own test after each session (0 = passes; reported, not a check):", final)
finally:
    srv.terminate()
    try: srv.wait(60)
    except Exception: srv.kill()
    for h in helpers:
        try: h.close()
        except Exception: pass
    for c in containers: subprocess.run(["docker", "rm", "-f", c], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
print("ALL PASSED" if not fails else f"{len(fails)} FAILED: {fails}")
sys.exit(1 if fails else 0)
