#!/usr/bin/env python3
"""The server's ledger against the server's own totals, and what is left of it when things end badly.

    tests/ledger_test.py <housho-serve binary> <model.gguf> [output dir]

Phases (each starts its own server; the tasks run in throw-away containers without network or host mounts):
  A  sessions that end in different ways at once: done, thought fork, thinking probe, harness deadline (DELETE).
     Then: the ledger's sums equal the scheduler's totals; then two more sessions, one abandoned by its harness,
     and SIGTERM to the server.
  B  SIGKILL to the server while sessions run: the last periodic records are what remains.
  C  KV pool far too small for the sessions, with the host tier and the page-bookkeeping check on: every session
     ends, nothing is corrupted, and evictions are counted per session.
Exit status 0 only if every check passed. Prints one line per check."""
import json, os, signal, subprocess, sys, threading, time, urllib.request, uuid
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "benchmarks", "harness"))
from housho_client import run_session, open_session, _call

BIN, MODEL = sys.argv[1], sys.argv[2]
OUT = sys.argv[3] if len(sys.argv) > 3 else "ledger_test_out"
PORT = int(os.environ.get("PORT", 8097)); BASE = f"http://127.0.0.1:{PORT}"
IMAGE = os.environ.get("IMAGE", "python:3.12-slim")
PHASES = os.environ.get("PHASES", "ABC")
# a thought fork is made at the first file write after the first turn (the state before that turn is what the branches inherit)
# Step 1 must not print anything that differs between runs: `ls -la` printed the directory's time, the second turn then
# saw a different prompt each run, and on 2026-12-23 the model finished without the write that starts the fork.
FORK = ("Step 1: run `ls /app | wc -l` and `python3 --version`, nothing else, and read the output. Step 2, in a later turn: use the write_file tool (not a shell redirect) "
        "to create /app/fizz.py, which prints FizzBuzz for 1 to 30, one per line. Step 3: run it and check the output has 30 lines.")
fails = []
def check(ok, what, detail=""):
    print(("PASS " if ok else "FAIL ") + what + (f"  [{detail}]" if detail else ""), flush=True)
    if not ok: fails.append(what)

def get(path):
    with urllib.request.urlopen(BASE + path, timeout=30) as r: return json.loads(r.read())

def start_server(data, env=None, args=()):
    e = dict(os.environ, HOUSHO_MOE_GROUP="16", HOUSHO_NATIVE_BATCH="1024", **(env or {}))
    os.makedirs(data, exist_ok=True)
    p = subprocess.Popen([BIN, "--model", MODEL, "--seqs", "16", "--ctx-per-seq", "32768", "--port", str(PORT), "--data", data, "--prefill-chunk", "1024", *args],
                         stdout=open(os.path.join(data, "..", os.path.basename(data) + ".log"), "w"), stderr=subprocess.STDOUT, env=e)
    for _ in range(240):
        try: get("/v1/stats"); return p
        except Exception:
            if p.poll() is not None: sys.exit("server did not start")
            time.sleep(2)
    sys.exit("server did not start in time")

containers = []
def container():
    name = "housho-ledger-" + uuid.uuid4().hex[:10]
    subprocess.run(["docker", "run", "-d", "--rm", "--name", name, "--network", "none", "--memory", "2g", "--cpus", "2", "--pids-limit", "512", IMAGE, "sh", "-c", "mkdir -p /app && sleep 3600"],
                   check=True, stdout=subprocess.DEVNULL)
    containers.append(name)
    def execute(command, timeout_s):
        try:
            r = subprocess.run(["docker", "exec", "-w", "/app", name, "timeout", "-s", "KILL", str(timeout_s), "bash", "-lc", command], capture_output=True, timeout=timeout_s + 30)
            return r.returncode, (r.stdout + r.stderr).decode("utf-8", "replace")[-100000:]
        except subprocess.TimeoutExpired:
            return 124, "timed out"
    return execute

VIRTUAL = dict(working_memory=True, file_pages=True, context_budget_max=24000, stall_turns=12, file_prefetch=True)
D = dict(agents=1, memory_tools=True, think_budget=3000, context_budget=12000, **VIRTUAL)
DYN = dict(D, think_budget=1024, think_adaptive=True, think_dynamic=True, think_budget_max=32768, answer_budget_max=12000)
EASY = "Write /app/fizz.py that prints FizzBuzz for 1 to 30, one per line, run it, and check the output has 30 lines."
HARD = ("Write /app/sched.py: a function plan(jobs) that takes a list of (name, duration, deadline, depends_on) and returns a start time for every job on one machine "
        "so that dependencies are respected and the number of late jobs is minimal; think carefully about the algorithm and its corner cases before writing, "
        "then write tests in /app/test_sched.py covering cycles, ties and empty input, and run them.")
LONG = ("Implement /app/minidb.py: an in-memory SQL engine supporting CREATE TABLE, INSERT, SELECT with WHERE, ORDER BY, GROUP BY with aggregates and inner joins, "
        "with a tokenizer, a parser and an executor, and a test file with at least 40 tests. Run the tests until all pass.")

def session(label, instruction, deadline, results, **opts):
    def run():
        try:
            res, _ = run_session(BASE, instruction, container(), deadline_s=deadline, workspace="/app", task_id=label, trial_id=label + "__t1", condition="test", **opts)
            results[label] = res.get("status")
        except Exception as e:
            results[label] = f"client error: {e}"
    t = threading.Thread(target=run, daemon=True); t.start(); return t

def ledger_files(data):
    out = {}
    for f in os.listdir(os.path.join(data, "ledger")):
        if f.endswith(".json"):
            l = json.load(open(os.path.join(data, "ledger", f)))        # a file that does not parse fails the test here
            out[l["task_id"]] = l
    return out

try:
    # ---------------- phase A ----------------
  if "A" in PHASES:
      data = os.path.join(OUT, "a"); srv = start_server(data)
      st0 = get("/v1/stats"); res = {}
      ts = [session("done", EASY, 900, res, **D),
            session("fork", FORK, 900, res, **dict(D, thought_branches=2, branch_diversify=True, branch_adopt_state=True)),
            session("probe", HARD, 300, res, **dict(DYN, think_probe=True, think_answer_reserve=12288)),
            session("deadline", LONG, 60, res, **D)]
      for t in ts: t.join()
      time.sleep(3)
      st1 = get("/v1/stats"); led = {l["task_id"]: l for l in get("/v1/ledger")["sessions"]}; files = ledger_files(data)
      print("session results:", res)
      check(set(led) == {"done", "fork", "probe", "deadline"}, "A: one ledger record per session, named by task_id", str(sorted(led)))
      check(all(files[k]["seq"] == led[k]["seq"] and files[k]["final"] for k in led), "A: the files on disk are the final records")
      check(led["deadline"]["status"] == "cancelled" and led["deadline"]["generated"]["total"] > 0, "A: the session stopped by the harness deadline has its tokens",
            f"{led['deadline']['generated']['total']} generated, {led['deadline']['prefill']['total']} prefill")
      gen = sum(l["generated"]["total"] for l in led.values()); pre = sum(l["prefill"]["total"] for l in led.values())
      dgen = st1["decode_tokens"] - st0["decode_tokens"]; dpre = st1["prefill_tokens"] - st0["prefill_tokens"]; busy = st1["busy_s"] - st0["busy_s"]
      check(gen == dgen, "A: generated tokens, sum over sessions == scheduler total", f"{gen} vs {dgen}")
      check(pre == dpre, "A: prefill tokens, sum over sessions == scheduler total", f"{pre} vs {dpre}")
      share = sum(l["gpu"]["gpu_row_share_s"] for l in led.values())
      check(abs(share - busy) <= 0.01 * busy + 0.05, "A: GPU row shares add up to the busy time", f"{share:.2f} vs {busy:.2f} s")
      check(all(l["gpu"]["gpu_step_s"] <= busy + 0.05 and l["gpu"]["gpu_step_s"] >= l["gpu"]["gpu_row_share_s"] - 0.05 for l in led.values()),
            "A: every session's measured pass time lies between its row share and the busy time", str({k: round(l["gpu"]["gpu_step_s"], 1) for k, l in led.items()}))
      for k, l in led.items():
          g = l["generated"]; p = l["prefill"]
          print(f"  {k}: generated {g['total']} = thinking {g['thinking']} (in discarded turns {g['thinking_in_discarded_turns']}) + answer {g['answer']} + tool call {g['tool_call']} + discarded {g['discarded']}"
                f" + probe {g['probe']} + fork plan {g['fork_plan']} + lesson {g['lesson']} + unclassified {g['unclassified']}")
          print(f"  {k}: prefill {p['total']} = initial {p['initial']} + new {p['new_information']} + recomputed {p['recomputed']} + other {p['other']} + probe {p['probe']} + fork plan {p['fork_plan']} + unclassified {p['unclassified']}")
          own = sum(b["scheduler"][a]["generated_tokens"] for b in l["branches"] for a in ("conversation", "probe", "fork_plan"))
          check(own == g["total"], f"A: {k}: branch accounts add up to the session", f"{own} vs {g['total']}")
          cls = sum(b["counters"]["generated_tokens"] + b["counters"]["probe_tokens"] + b["counters"]["lesson_tokens"] for b in l["branches"] if b["counters"]) + g["fork_plan"]
          # the agents' own token counts (turn by turn) against the scheduler's: equal once every agent has ended
          check(cls == g["total"] or not all(b["ended"] for b in l["branches"]), f"A: {k}: the agents' own counts equal the scheduler's count", f"{cls} vs {g['total']}")
      f = led["fork"]
      check(f["thought_fork"]["branches"] >= 2 and f["thought_fork"]["generated_tokens"] > 0 and sum(b["role"] == "branch" for b in f["branches"]) >= 2,
            "A: thought fork: every branch is in the ledger with its tokens", json.dumps(f["thought_fork"]))
      p = led["probe"]
      check(p["probe"]["probes_counted_by_agents"] > 0 and p["probe"]["generated_tokens"] > 0 and p["probe"]["contexts"] == p["probe"]["probes_counted_by_agents"],
            "A: probes: counted in their own account", json.dumps(p["probe"]))
      check(os.path.getsize(os.path.join(data, "ledger", led["done"]["session_id"] + ".turns.jsonl")) > 0, "A: per-turn records exist")
      turns = [json.loads(x) for x in open(os.path.join(data, "ledger", led["done"]["session_id"] + ".turns.jsonl"))]
      check(sum(t["generated"] for t in turns) == led["done"]["branches"][0]["counters"]["generated_tokens"], "A: per-turn records add up to the agent's count",
            f"{sum(t['generated'] for t in turns)} vs {led['done']['branches'][0]['counters']['generated_tokens']}")
      # abandoned by the harness (no DELETE, no polling), and one running normally; then SIGTERM
      sid = open_session(BASE, LONG, task_id="abandoned", trial_id="abandoned__t1", condition="test", **D)
      res2 = {}; session("running", LONG, 900, res2, **D)
      time.sleep(45)
      srv.send_signal(signal.SIGTERM); rc = srv.wait(timeout=60)
      files = ledger_files(data)
      check(rc == -signal.SIGTERM, "A: SIGTERM still ends the server as SIGTERM", f"exit {rc}")
      for k in ("abandoned", "running"):
          l = files.get(k)
          check(bool(l) and l["server_end"] and not l["final"] and l["prefill"]["total"] > 0, f"A: {k}: record written at SIGTERM, marked not final",
                f"state {l and l['state']}, {l and l['server_end']}, generated {l and l['generated']['total']}, prefill {l and l['prefill']['total']}")
      check(files["running"]["generated"]["total"] > 0, "A: running: tokens generated before SIGTERM are in the record", str(files["running"]["generated"]["total"]))
      json.dump({"ledger": files, "stats_before": st0, "stats_after": st1}, open(os.path.join(OUT, "phase_a.json"), "w"), indent=1)

    # ---------------- phase B ----------------
  if "B" in PHASES:
      data = os.path.join(OUT, "b"); srv = start_server(data); res = {}
      session("k1", LONG, 900, res, **D); session("k2", HARD, 900, res, **D)
      time.sleep(40)
      before = {l["task_id"]: l for l in get("/v1/ledger")["sessions"]}
      time.sleep(1.0)
      t_kill = time.time() * 1000; srv.kill(); srv.wait(timeout=60)
      files = ledger_files(data)
      for k in ("k1", "k2"):
          l = files.get(k)
          check(bool(l) and not l["final"] and l["server_end"] is None and l["generated"]["total"] >= before[k]["generated"]["total"] > 0,
                f"B: {k}: after SIGKILL the last periodic record is on disk and parses", f"generated {l and l['generated']['total']} (>= {before[k]['generated']['total']} seen 1 s earlier)")
          check(bool(l) and 0 <= t_kill - l["written_unix_ms"] <= 2500, f"B: {k}: that record is at most one period old", f"{(t_kill - l['written_unix_ms']) / 1000:.2f} s")
          tp = os.path.join(data, "ledger", l["session_id"] + ".turns.jsonl")
          n_lines = sum(1 for _ in open(tp)) if os.path.exists(tp) else 0
          check(n_lines >= l["counters_through"]["turns"] > 0 or (n_lines == 0 and l["counters_through"]["turns"] == 0), f"B: {k}: every turn counted in the record has its per-turn line",
                f"{n_lines} lines, {l['counters_through']['turns']} turns in the record")
      json.dump({"ledger": files}, open(os.path.join(OUT, "phase_b.json"), "w"), indent=1)

    # ---------------- phase C ----------------
  if "C" in PHASES:
      data = os.path.join(OUT, "c"); srv = start_server(data, env={"HOUSHO_NATIVE_KV_GIB": os.environ.get("C_KV_GIB", "0.25"), "HOUSHO_KV_HOST_GIB": "8", "HOUSHO_KV_CHECK": "1"})
      st0 = get("/v1/stats"); res = {}
      ts = [session(f"p{i}", LONG if i % 2 else HARD, 240, res, **D) for i in range(6)]
      for t in ts: t.join()
      time.sleep(3)
      alive = srv.poll() is None
      check(alive, "C: the server survived the pressure run")
      st1 = get("/v1/stats") if alive else {}; led = {l["task_id"]: l for l in get("/v1/ledger")["sessions"]} if alive else ledger_files(data)
      print("session results:", res)
      check(len(res) == 6 and all(str(v) in ("done", "timeout") or str(v).startswith("done") for v in res.values()), "C: every session ended as done or by the harness deadline, none with an error", str(res))
      ev = sum(l["kv"]["evictions"] for l in led.values()); rs = sum(l["kv"]["restores"] for l in led.values())
      eng = (st1.get("memory") or {})
      check(ev > 0 and rs > 0, "C: evictions and restores happened and are counted per session", f"{ev} evictions, {rs} restores over sessions; engine {eng.get('evictions')} / {eng.get('restores')}")
      check(ev <= (eng.get("evictions") or 0) and sum(l["kv"]["pages_to_host"] for l in led.values()) <= (eng.get("pages_to_host") or 0),
            "C: per-session eviction counts do not exceed the engine's totals", f"pages to host {sum(l['kv']['pages_to_host'] for l in led.values())} of {eng.get('pages_to_host')}")
      gen = sum(l["generated"]["total"] for l in led.values())
      check(alive and gen == st1["decode_tokens"] - st0["decode_tokens"], "C: generated tokens, sum over sessions == scheduler total", f"{gen} vs {alive and st1['decode_tokens'] - st0['decode_tokens']}")
      log = open(os.path.join(OUT, "c.log")).read()
      bad = [w for w in ("illegal memory", "decode failed", "page table", "kv check", "prefetch threw", "logic_error") if w in log]
      check(not bad, "C: no memory error, failed decode or bookkeeping violation in the server log", str(bad))
      print("  mem_waits", st1.get("mem_waits"), "mem_defers", st1.get("mem_defers"), "kv", json.dumps(eng))
      if alive: srv.send_signal(signal.SIGTERM); srv.wait(timeout=60)
      json.dump({"ledger": led, "stats_before": st0, "stats_after": st1, "results": res}, open(os.path.join(OUT, "phase_c.json"), "w"), indent=1)
finally:
    for c in containers: subprocess.run(["docker", "kill", c], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run(["pkill", "-x", "housho-serve"], stdout=subprocess.DEVNULL)
print(f"{'FAILED: ' + '; '.join(fails) if fails else 'ALL PASSED'}")
sys.exit(1 if fails else 0)
