#!/usr/bin/env python3
"""Budgeted thought fork: does it fork, stay within its bound, record what it did and return control.

    tests/btf_test.py <housho-serve binary> <model.gguf> [output dir]

One server, three sessions on a small repair task whose own test fails at first (the task asks for reading turns
before any change, and air_stall is lowered to 1, so that the agent counts as stuck early; these are test settings,
not a condition of any comparison):
  btf        task budget 40,000, share 0.2: a fork is expected.
  nobudget   share 0.005 (200 tokens): no fork can be afforded; the agent must simply go on.
  plain      the same task without btf: the flag off changes nothing (no btf counters).
Checks: a fork was made with 2 to 4 branches, each with a hypothesis and a check; tokens of all forks stay within
the bound plus at most one turn per branch; every branch has ended and has a logged outcome; rung decisions are
recorded with their evidence; adoption is one of the three recorded kinds; the ledger's sums equal the scheduler's
totals; no context is left over. Exit status 0 only if every check passed. No official verifier is involved."""
import json, os, subprocess, sys, threading, time, urllib.request, uuid
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "benchmarks", "harness"))
from housho_client import run_session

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

containers = []
def container():
    name = "housho-btf-" + uuid.uuid4().hex[:10]
    subprocess.run(["docker", "run", "-d", "--rm", "--name", name, "--network", "none", "--memory", "2g", "--cpus", "2", "--pids-limit", "512", IMAGE, "sh", "-c", "mkdir -p /app/inv && sleep 3600"],
                   check=True, stdout=subprocess.DEVNULL)
    containers.append(name)
    for path, text in FILES.items():
        subprocess.run(["docker", "exec", "-i", name, "sh", "-c", f"cat > /app/{path}"], input=text.encode(), check=True)
    def execute(command, timeout_s):
        try:
            r = subprocess.run(["docker", "exec", "-w", "/app", name, "timeout", "-s", "KILL", str(timeout_s), "bash", "-lc", command], capture_output=True, timeout=timeout_s + 30)
            return r.returncode, (r.stdout + r.stderr).decode("utf-8", "replace")[-100000:]
        except subprocess.TimeoutExpired:
            return 124, "timed out"
    return execute, name

VIRTUAL = dict(working_memory=True, file_pages=True, context_budget_max=24000, stall_turns=12, file_prefetch=True)
DYN = dict(think_budget=1024, think_adaptive=True, think_dynamic=True, think_budget_max=32768, answer_budget_max=12000)
AIR = dict(agents=1, memory_tools=True, adaptive_runtime=True, thought_branches=-1, thought_branches_max=16, branch_diversify=True, branch_adopt_state=True, verifier_search=True, **VIRTUAL, **DYN)
BTF = dict(AIR, thought_branches=3, thought_branches_max=4, verifier_search=False, btf=True, btf_branches=3, btf_rung_tokens=1500, btf_think_budget=2048, air_stall=1, token_budget=40000)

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
    st0 = get("/v1/stats"); res = {}; final = {}
    def session(label, **opts):
        def run():
            ex, name = container()
            try:
                r, _ = run_session(BASE, TASK, ex, deadline_s=1500, workspace="/app", task_id=label, trial_id=label + "__t1", condition="btf-test", **opts)
                res[label] = r
                final[label] = subprocess.run(["docker", "exec", "-w", "/app", name, "python3", "test_inv.py"], capture_output=True).returncode
            except Exception as e:
                res[label] = {"status": f"client error: {e}"}
        t = threading.Thread(target=run, daemon=True); t.start(); return t
    ts = [session("btf", **dict(BTF, btf_share=0.2)), session("nobudget", **dict(BTF, btf_share=0.005)),
          session("plain", **dict(AIR, thought_branches=0, air_stall=1, token_budget=40000))]
    for t in ts: t.join()
    time.sleep(3)
    st1 = get("/v1/stats"); led = {l["task_id"]: l for l in get("/v1/ledger")["sessions"]}
    json.dump({"results": res, "own_test_exit_after": final, "ledger": led}, open(os.path.join(OUT, "btf_test.json"), "w"), indent=1)
    for k, r in res.items(): print(k, {x: r.get(x) for x in ("status", "turns", "generated_tokens", "btf_forks", "btf_branches", "btf_rungs", "btf_eliminated", "btf_generated", "btf_cap",
                                                            "btf_adopt_solved", "btf_adopt_partial", "btf_findings_only", "btf_skipped_no_budget", "btf_skipped_no_plan", "btf_plan_tokens", "btf_report_tokens")},
                                    "own test exit afterwards:", final.get(k))
    b = res.get("btf", {}); nb = res.get("nobudget", {}); pl = res.get("plain", {})
    check(all(str(r.get("status", "")).split(":")[0] in ("done", "budget", "max_turns") for r in res.values()), "every session ended by itself or at its budget", str({k: r.get("status") for k, r in res.items()}))
    check(b.get("btf_forks", 0) >= 1, "btf: a budgeted fork was made", f"{b.get('btf_forks')} fork(s), skipped for budget {b.get('btf_skipped_no_budget')}, for plan {b.get('btf_skipped_no_plan')}")
    log = b.get("btf_branch_log", []); ev = b.get("btf_evals", [])
    per_fork = {}
    for x in log: per_fork.setdefault(x["fork"], []).append(x)
    check(bool(per_fork) and all(2 <= len(v) <= 4 for v in per_fork.values()), "btf: 2 to 4 branches per fork", str({k: len(v) for k, v in per_fork.items()}))
    check(bool(log) and all(len(x["hypothesis"]) > 8 and len(x["check"]) > 4 for x in log), "btf: every branch has a hypothesis and a check")
    check(len({x["hypothesis"] for x in log}) == len(log), "btf: the hypotheses of the branches differ")
    check(bool(log) and all(x["status"] and x["outcome"] for x in log), "btf: every branch ended with a recorded outcome", str([(x["status"], x["outcome"][:28]) for x in log]))
    check(b.get("btf_cap") == 8000, "btf: the bound is the share of the task budget", str(b.get("btf_cap")))
    slack = 2048 + 1024                                      # one turn: the branch's thinking bound plus an answer
    check(b.get("btf_generated", 0) <= b.get("btf_cap", 0) + slack * max(1, len(log)), "btf: tokens of all forks within the bound plus at most one turn per branch",
          f"{b.get('btf_generated')} of {b.get('btf_cap')}")
    check(bool(ev) and all("decision" in e and e["decision"] for e in ev), "btf: rung decisions recorded with their evidence", f"{len(ev)} evaluations, {b.get('btf_rungs')} rungs")
    kinds = (b.get("btf_adopt_solved", 0), b.get("btf_adopt_partial", 0), b.get("btf_findings_only", 0))
    check(sum(kinds) == b.get("btf_forks", -1), "btf: every fork ended in exactly one recorded kind of return", f"solved {kinds[0]}, partial {kinds[1]}, findings only {kinds[2]}")
    lb = [x for x in led.get("btf", {}).get("branches", []) if x["role"] == "branch"]
    check(len(lb) == len(log) and all(x["ended"] for x in lb), "btf: the ledger has every branch, ended", f"{len(lb)} in ledger, {len(log)} logged")
    check(sum(x["scheduler"]["conversation"]["generated_tokens"] for x in lb) + b.get("btf_plan_tokens", 0) == b.get("btf_generated"), "btf: the runtime's fork tokens equal the scheduler's count for the branches plus the plan",
          f"{sum(x['scheduler']['conversation']['generated_tokens'] for x in lb)} + {b.get('btf_plan_tokens')} vs {b.get('btf_generated')}")
    check(nb.get("btf_forks", 0) == 0 and nb.get("btf_branches", 0) == 0, "nobudget: no fork when the bound cannot pay for one", f"skipped {nb.get('btf_skipped_no_budget')}")
    check(pl.get("btf_forks", 0) == 0 and pl.get("btf_generated", 0) == 0, "plain: nothing of btf without the flag")
    gen = sum(l["generated"]["total"] for l in led.values()); pre = sum(l["prefill"]["total"] for l in led.values())
    check(gen == st1["decode_tokens"] - st0["decode_tokens"], "generated tokens, sum over sessions == scheduler total", f"{gen} vs {st1['decode_tokens'] - st0['decode_tokens']}")
    check(pre == st1["prefill_tokens"] - st0["prefill_tokens"], "prefill tokens, sum over sessions == scheduler total", f"{pre} vs {st1['prefill_tokens'] - st0['prefill_tokens']}")
    check(st1.get("live_contexts", 0) == 0, "no context is left over", str(st1.get("live_contexts")))
    print("own test after each session (0 = passes; reported, not a check):", final)
finally:
    srv.terminate()
    try: srv.wait(60)
    except Exception: srv.kill()
    for c in containers: subprocess.run(["docker", "rm", "-f", c], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
print("ALL PASSED" if not fails else f"{len(fails)} FAILED: {fails}")
sys.exit(1 if fails else 0)
