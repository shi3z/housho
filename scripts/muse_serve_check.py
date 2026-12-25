#!/usr/bin/env python3
"""Functional checks of a running housho-serve with Muse Glimmer loaded (standard library only).

    muse_serve_check.py --server http://127.0.0.1:8188 --out DIR [checks ...]

Checks (all when none is named):
    smoke        one conversation (system + user), the model file's sampling, streamed: reasoning / visible / raw
    session      a second turn in the same session evaluates only the new turn
    concurrent   4 conversations at once against each one alone: greedy tokens, then seeded sampling
    cancel       a generation stopped by /v1/chat/cancel, and one stopped by the client closing the connection
    fork         a session forked; both go on separately from the shared context
    tools        the agent runtime (/v1/sessions) on a task that needs tool calls, commands run in a scratch directory

Every check prints what it saw and a line `CHECK <name>: PASS|FAIL`; the exit status is the number of failures.
These are functional checks of the runtime. Nothing here measures the model's quality."""
import argparse
import http.client
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "benchmarks", "harness"))

FAILS = []


def verdict(name, ok, why=""):
    print(f"CHECK {name}: {'PASS' if ok else 'FAIL'}{(' -- ' + why) if why else ''}", flush=True)
    if not ok:
        FAILS.append(name)


def call(base, method, path, body=None, timeout=900):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(base + path, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode() or "{}")
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode() or "{}")


def stats(base):
    return call(base, "GET", "/v1/stats")[1]


def chat(base, messages, stream=False, on_chunk=None, **kw):
    """One reply. Returns a dict: message (assembled from the stream when streamed), finish, usage, housho, chunks, t_first."""
    body = dict(kw, messages=messages)
    if not stream:
        code, r = call(base, "POST", "/v1/chat/completions", body)
        if code != 200:
            return {"error": r, "status": code}
        ch = r["choices"][0]
        return {"message": ch["message"], "finish": ch["finish_reason"], "usage": r["usage"], "housho": r["housho"], "chunks": 0}
    body.update(stream=True, stream_options={"include_usage": True})
    u = urllib.parse.urlparse(base)
    conn = http.client.HTTPConnection(u.hostname, u.port, timeout=900)
    conn.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
    resp = conn.getresponse()
    if resp.status != 200:
        return {"error": json.loads(resp.read().decode() or "{}"), "status": resp.status}
    out = {"message": {"role": "assistant", "content": ""}, "finish": None, "usage": None, "housho": None, "chunks": 0, "t_first": None, "order": []}
    reasoning, calls, t0 = "", [], time.time()
    for raw in resp:
        line = raw.decode().strip()
        if not line.startswith("data: "):
            continue
        if line == "data: [DONE]":
            out["done"] = True
            break
        c = json.loads(line[6:])
        out["chunks"] += 1
        if c.get("usage"):
            out["usage"], out["housho"] = c["usage"], c.get("housho")
        if c.get("error"):
            out["error"] = c["error"]
        for ch in c.get("choices") or []:
            d = ch.get("delta") or {}
            if ch.get("finish_reason"):
                out["finish"] = ch["finish_reason"]
            for key in ("reasoning_content", "content", "tool_calls"):
                if d.get(key):
                    if out["t_first"] is None:
                        out["t_first"] = time.time() - t0
                    if not out["order"] or out["order"][-1] != key:
                        out["order"].append(key)
            reasoning += d.get("reasoning_content") or ""
            out["message"]["content"] += d.get("content") or ""
            for tc in d.get("tool_calls") or []:
                calls.append({k: v for k, v in tc.items() if k != "index"})
        if on_chunk and on_chunk(out, conn) is False:
            out["aborted"] = True
            break
    conn.close()
    if reasoning:
        out["message"]["reasoning_content"] = reasoning
    if calls:
        out["message"]["tool_calls"] = calls
    return out


def show(title, r):
    print(f"--- {title}")
    if "error" in r:
        print("  ERROR", r)
        return
    m, u, h = r["message"], r.get("usage") or {}, r.get("housho") or {}
    print(f"  reasoning: {m.get('reasoning_content', '')!r}")
    print(f"  visible:   {m.get('content', '')!r}")
    if m.get("tool_calls"):
        print(f"  calls:     {json.dumps(m['tool_calls'])}")
    print(f"  raw:       {h.get('raw', '')!r}")
    d = u.get("completion_tokens_details") or {}
    print(f"  finish {r['finish']}, stop {h.get('stop_reason')}, context {h.get('context')}; prompt {u.get('prompt_tokens')} tokens "
          f"(reused {h.get('reused_context_tokens')}, evaluated {h.get('evaluated_prompt_tokens')}), generated {u.get('completion_tokens')} = "
          f"reasoning {d.get('reasoning_tokens')} + visible {d.get('visible_tokens')} + tool call {d.get('tool_call_tokens')} + framing {d.get('framing_tokens')}; "
          f"sampling {json.dumps(h.get('sampling'))}; first token {h.get('first_token_s', 0):.2f} s, total {h.get('total_s', 0):.2f} s", flush=True)


def sums(r):
    u = r.get("usage") or {}
    d = u.get("completion_tokens_details") or {}
    return u.get("completion_tokens") == sum(d.get(k, 0) for k in ("reasoning_tokens", "visible_tokens", "tool_call_tokens", "framing_tokens"))


def check_smoke(a):
    msgs = [{"role": "system", "content": "You are a concise assistant."}, {"role": "user", "content": "What is 17 + 25? Answer with the number and one short sentence."}]
    r = chat(a.server, msgs, stream=True, max_tokens=a.tokens, reasoning_effort="low")
    show("smoke: system + user, the file's sampling, streamed", r)
    if "error" in r:
        return verdict("smoke", False, "request failed")
    h = r["housho"] or {}
    s = h.get("sampling") or {}
    official = abs(s.get("temperature", 0) - 1.0) < 1e-6 and abs(s.get("top_p", 0) - 0.95) < 1e-6 and s.get("top_k") == 64
    print(f"  stream: {r['chunks']} chunks, first delta after {r['t_first']:.2f} s, order of deltas {r['order']}")
    verdict("smoke", bool(r.get("done")) and r["finish"] in ("stop", "length") and official and sums(r) and bool(r["message"]["content"] or r["message"].get("reasoning_content")),
            f"finish {r['finish']}, official sampling {official}, token classes add up {sums(r)}")
    return msgs, r


def check_session(a):
    sid = f"check-session-{os.getpid()}"
    msgs = [{"role": "user", "content": "The code word is zebra-41. Reply with the single word OK."}]
    r1 = chat(a.server, msgs, session_id=sid, max_tokens=a.tokens, reasoning_effort="low", temperature=0)
    show("session: first turn", r1)
    if "error" in r1:
        return verdict("session", False, "request failed")
    msgs2 = msgs + [r1["message"], {"role": "user", "content": "What is the code word? Reply with the code word only."}]
    r2 = chat(a.server, msgs2, session_id=sid, max_tokens=a.tokens, reasoning_effort="low", temperature=0, stream=True)
    show("session: second turn in the same session (streamed)", r2)
    # the same second turn in a context of its own: what the session must equal when greedy
    r3 = chat(a.server, msgs2, max_tokens=a.tokens, reasoning_effort="low", temperature=0)
    show("the same conversation rendered from the messages in a new context", r3)
    ok = "error" not in r2 and r2["housho"]["context"] == "continued" and r2["housho"]["reused_context_tokens"] > 0 and \
        r2["housho"]["evaluated_prompt_tokens"] < r1["usage"]["prompt_tokens"]
    same = "error" not in r3 and r3["housho"]["raw"] == r2["housho"]["raw"]
    print(f"  second turn evaluated {r2['housho']['evaluated_prompt_tokens']} prompt tokens, reused {r2['housho']['reused_context_tokens']}; "
          f"new context evaluated {r3['housho']['evaluated_prompt_tokens']}; replies identical: {same}")
    if not same:
        print("  (the new context holds the template's rendering of the first reply, the session what the model generated; they are the same tokens only "
              "when the reply's own text round-trips through the template)")
    code, _ = call(a.server, "DELETE", f"/v1/chat/sessions/{sid}")
    verdict("session", ok and code == 200, f"continued in place {ok}, closed {code}; greedy reply equal to a new context: {same}")


PROMPTS = ["Name the largest planet of the solar system in one sentence.", "Give one word that rhymes with 'light'.",
           "What is the chemical symbol of gold? One short sentence.", "Count from 1 to 5, separated by commas."]


def run_many(a, concurrent, seeded=False, **kw):
    out = [None] * len(PROMPTS)

    def one(i):
        extra = {"seed": 1000 + i} if seeded else {}
        out[i] = chat(a.server, [{"role": "user", "content": PROMPTS[i]}], max_tokens=a.batch_tokens, reasoning_effort="low", **kw, **extra)

    if concurrent:
        th = [threading.Thread(target=one, args=(i,)) for i in range(len(PROMPTS))]
        [t.start() for t in th]
        [t.join() for t in th]
    else:
        for i in range(len(PROMPTS)):
            one(i)
    return out


def check_concurrent(a):
    def hist(s):
        return dict(zip(s["decode_rows_hist_buckets"], s["decode_rows_hist_steps"]))

    solo = run_many(a, False, temperature=0)
    s0 = stats(a.server)
    both = run_many(a, True, temperature=0)
    s1 = stats(a.server)
    if any("error" in r for r in solo + both):
        print([r.get("error") for r in solo + both])
        return verdict("concurrent", False, "request failed")
    h0, h1 = hist(s0), hist(s1)
    batched = {k: h1[k] - h0[k] for k in h1 if h1[k] != h0[k]}
    print(f"--- concurrent: 4 conversations, {a.batch_tokens} tokens each, greedy")
    print(f"  decode steps by rows in the step during the concurrent run: {batched}")
    n_same = 0
    for i, (x, y) in enumerate(zip(solo, both)):
        same = x["housho"]["raw"] == y["housho"]["raw"]
        n_same += same
        print(f"  {i}: {'identical' if same else 'DIFFERENT'}  alone {x['housho']['raw'][:110]!r}")
        if not same:
            print(f"     together {y['housho']['raw'][:110]!r}")
    together = sum(v for k, v in batched.items() if k not in ("0", "1")) > 0
    verdict("concurrent_greedy", n_same == len(PROMPTS) and together, f"{n_same} of {len(PROMPTS)} greedy replies identical alone and together; steps with several decoding rows: {together}")

    # seeded sampling at the file's settings: twice alone (is a seed reproducible at all), then together
    s_a = run_many(a, False, seeded=True)
    s_b = run_many(a, False, seeded=True)
    s_c = run_many(a, True, seeded=True)
    if any("error" in r for r in s_a + s_b + s_c):
        return verdict("concurrent_seeded", False, "request failed")
    rep = sum(x["housho"]["raw"] == y["housho"]["raw"] for x, y in zip(s_a, s_b))
    ind = sum(x["housho"]["raw"] == y["housho"]["raw"] for x, y in zip(s_a, s_c))
    diff_from_greedy = sum(x["housho"]["raw"] != y["housho"]["raw"] for x, y in zip(s_a, solo))
    print(f"--- seeded sampling (temperature 1.0, top_p 0.95, top_k 64, seeds 1000..{1000 + len(PROMPTS) - 1})")
    for i, (x, y, z) in enumerate(zip(s_a, s_b, s_c)):
        print(f"  {i}: alone {x['housho']['raw'][:90]!r}\n     again alone: {'identical' if x['housho']['raw'] == y['housho']['raw'] else 'DIFFERENT'}; "
              f"together: {'identical' if x['housho']['raw'] == z['housho']['raw'] else 'DIFFERENT'}")
    print(f"  the same seed alone twice: {rep} of {len(PROMPTS)} identical; alone against together: {ind} of {len(PROMPTS)} identical; "
          f"differs from the greedy reply in {diff_from_greedy} of {len(PROMPTS)}")
    s2 = stats(a.server)
    print(f"  sampled tokens so far: {s2['sampled_from_candidates']} from the GPU's candidates, {s2['sampled_from_full_row']} from a whole row read back")
    verdict("seed_reproducible", rep == len(PROMPTS), f"{rep} of {len(PROMPTS)}")
    verdict("seed_batch_independent", ind == len(PROMPTS), f"{ind} of {len(PROMPTS)} (reported, see the text above)")


def check_cancel(a):
    msgs = [{"role": "user", "content": "Write a long, detailed essay about the history of the bicycle, at least 800 words."}]
    # 1. by request
    sid = f"check-cancel-{os.getpid()}"
    seen = {"n": 0, "t": None}

    def on_chunk(out, conn):
        seen["n"] += 1
        if seen["n"] == 12:
            seen["t"] = time.time()
            code, r = call(a.server, "POST", "/v1/chat/cancel", {"session_id": sid})
            print(f"  cancel sent after 12 chunks: HTTP {code}")

    p0 = stats(a.server)
    r = chat(a.server, msgs, stream=True, on_chunk=on_chunk, session_id=sid, max_tokens=600, reasoning_effort="low")
    dt = time.time() - seen["t"] if seen["t"] else -1
    if "error" in r and "usage" not in r:
        print(r)
        return verdict("cancel", False, "request failed")
    u = r.get("usage") or {}
    print(f"--- cancel by request: finish {r['finish']}, {u.get('completion_tokens')} of at most 600 tokens generated, stream ended {dt:.2f} s after the cancel, stop reason {(r.get('housho') or {}).get('stop_reason')}")
    ok1 = r["finish"] == "cancelled" and (u.get("completion_tokens") or 600) < 300 and 0 <= dt < 10
    # the session is usable again (its context starts again)
    r2 = chat(a.server, [{"role": "user", "content": "Reply with the single word READY."}], session_id=sid, max_tokens=a.tokens, reasoning_effort="low")
    show("the cancelled session, next request", r2)
    ok1 = ok1 and "error" not in r2 and r2["finish"] in ("stop", "length")
    call(a.server, "DELETE", f"/v1/chat/sessions/{sid}")
    # 2. by the client going away
    c0 = stats(a.server)["chat"]["cancelled"]

    def drop(out, conn):
        if out["chunks"] >= 12:
            return False

    t0 = time.time()
    r3 = chat(a.server, msgs, stream=True, on_chunk=drop, max_tokens=600, reasoning_effort="low")
    gone_after = None
    for _ in range(100):
        s = stats(a.server)
        if s["chat"]["cancelled"] > c0 and s["places_used"] == p0["places_used"]:
            gone_after = time.time() - t0
            break
        time.sleep(0.2)
    s = stats(a.server)
    print(f"--- cancel by closing the connection after {r3['chunks']} chunks: generation stopped and its place free again after "
          f"{'%.2f s' % gone_after if gone_after is not None else 'MORE THAN 20 s'}; places used {s['places_used']} (before the check {p0['places_used']}), live contexts {s['live_contexts']}")
    verdict("cancel", ok1 and gone_after is not None, f"by request {ok1}, by disconnect {gone_after is not None}")


def check_fork(a):
    pa, pb = f"check-fork-a-{os.getpid()}", f"check-fork-b-{os.getpid()}"
    msgs = [{"role": "user", "content": "Remember two facts: the box is blue and the key is under the mat. Reply with the single word OK."}]
    f0 = stats(a.server)
    r1 = chat(a.server, msgs, session_id=pa, max_tokens=a.tokens, reasoning_effort="low", temperature=0)
    show("fork: the parent session's first turn", r1)
    if "error" in r1:
        return verdict("fork", False, "request failed")
    base = msgs + [r1["message"]]
    qa = base + [{"role": "user", "content": "Which colour is the box? One word."}]
    qb = base + [{"role": "user", "content": "Where is the key? Four words at most."}]
    rb = chat(a.server, qb, session_id=pb, fork_from=pa, max_tokens=a.tokens, reasoning_effort="low", temperature=0)
    show("fork: the child (forked from the parent, asks about the key)", rb)
    ra = chat(a.server, qa, session_id=pa, max_tokens=a.tokens, reasoning_effort="low", temperature=0)
    show("fork: the parent goes on (asks about the box)", ra)
    # the child's question in a context that was never forked: the fork must give the same greedy tokens as continuing the parent would
    pc = f"check-fork-c-{os.getpid()}"
    c1 = chat(a.server, msgs, session_id=pc, max_tokens=a.tokens, reasoning_effort="low", temperature=0)
    rc = chat(a.server, qb, session_id=pc, max_tokens=a.tokens, reasoning_effort="low", temperature=0) if "error" not in c1 else c1
    show("reference: the child's question asked in an unforked session with the same first turn", rc)
    f1 = stats(a.server)
    for s in (pa, pb, pc):
        call(a.server, "DELETE", f"/v1/chat/sessions/{s}")
    if any("error" in r for r in (ra, rb, rc)):
        return verdict("fork", False, "request failed")
    ok = rb["housho"]["context"] == "continued" and rb["housho"].get("forked_from") == pa and rb["housho"]["reused_context_tokens"] > 0 and \
        ra["housho"]["context"] == "continued" and f1["forks"] > f0["forks"]
    same_first = c1["housho"]["raw"] == r1["housho"]["raw"]
    same = rc["housho"]["raw"] == rb["housho"]["raw"]
    print(f"  scheduler forks {f0['forks']} -> {f1['forks']}; child reused {rb['housho']['reused_context_tokens']} tokens of the parent's context and evaluated "
          f"{rb['housho']['evaluated_prompt_tokens']}; parent afterwards reused {ra['housho']['reused_context_tokens']}, evaluated {ra['housho']['evaluated_prompt_tokens']}")
    print(f"  greedy: first turn equal in the reference session: {same_first}; forked child equal to the unforked reference: {same}")
    verdict("fork", ok and same_first and same, f"fork mechanics {ok}, child's tokens equal to an unforked session {same}")


def check_tools(a):
    from housho_client import run_session
    work = tempfile.mkdtemp(prefix="muse_tools_", dir=a.out)
    with open(os.path.join(work, "numbers.txt"), "w") as f:
        f.write("12\n30\n8\n")

    def execute(command, timeout_s):
        try:
            p = subprocess.run(["bash", "-c", command], cwd=work, capture_output=True, text=True, timeout=min(timeout_s, 60), errors="replace")
            return p.returncode, (p.stdout + p.stderr)[-20000:]
        except subprocess.TimeoutExpired:
            return 124, "timeout"

    task = ("In the workspace there is a file numbers.txt with one integer per line. Read it, add the numbers up, and write the sum as a single line "
            "into a new file sum.txt. Then read sum.txt back to check it and report the sum.")
    t0 = time.time()
    res, trace = run_session(a.server, task, execute, deadline_s=a.tools_deadline, workspace=work, agents=1, memory_tools=False, max_tokens=700, max_turns=10,
                             reasoning=a.tools_reasoning, context_budget=0, run_timeout_s=30)
    print(f"--- tools: agent session in {work} ({time.time() - t0:.0f} s)")
    for t in trace:
        print(f"  t={t['t']:.1f}s exit {t['exit_code']}: {t['command'][:160]!r}\n      -> {t['output_head'][:120]!r}")
    keep = {k: res.get(k) for k in ("status", "turns", "tool_calls", "generated_tokens", "think_tokens", "visible_tokens", "call_tokens", "lead_prompt_tokens", "lead_cached_tokens", "cutoffs") if k in res}
    print(f"  result: {json.dumps(keep)}")
    print(f"  final text: {str(res.get('final_text', res.get('text', '')))[:400]!r}")
    got = None
    try:
        got = open(os.path.join(work, "sum.txt")).read().strip()
    except OSError:
        pass
    print(f"  sum.txt: {got!r} (expected '50')")
    with open(os.path.join(a.out, "tools_result.json"), "w") as f:
        json.dump({"result": res, "trace": trace, "sum_txt": got}, f, indent=1)
    verdict("tools", res.get("status") == "done" and len(trace) >= 2 and got == "50", f"status {res.get('status')}, {len(trace)} commands, sum.txt {got!r}")


def check_thoughtfork(a):
    """A thought fork in an agent session: the runtime asks for lines of attack, forks the context into branches that share
    its KV pages, each branch works in a copy of the workspace, one is adopted. Named explicitly; not in the default set."""
    from housho_client import run_session
    work = tempfile.mkdtemp(prefix="muse_fork_", dir=a.out)
    open(os.path.join(work, "README"), "w").write("scratch\n")

    def execute(command, timeout_s):
        try:
            p = subprocess.run(["bash", "-c", command], cwd=work, capture_output=True, text=True, timeout=min(timeout_s, 60), errors="replace")
            return p.returncode, (p.stdout + p.stderr)[-20000:]
        except subprocess.TimeoutExpired:
            return 124, "timeout"

    f0 = stats(a.server)
    t0 = time.time()
    res, trace = run_session(a.server, "Look at the workspace, then create fork.txt containing the word branch.", execute, deadline_s=a.tools_deadline, workspace=work,
                             agents=1, memory_tools=False, max_tokens=500, max_turns=8, reasoning=a.tools_reasoning, context_budget=0, run_timeout_s=30,
                             thought_branches=2, branch_diversify=True, branch_adopt_state=True)
    f1 = stats(a.server)
    print(f"--- thought fork: agent session in {work} ({time.time() - t0:.0f} s)")
    for t in trace:
        print(f"  t={t['t']:.1f}s exit {t['exit_code']}: {t['command'][:150]!r}")
    keep = {k: res.get(k) for k in ("status", "turns", "tool_calls", "generated_tokens", "think_tokens", "thought_forks", "branches", "branch_generated", "branch_state_adopted",
                                    "branch_plans", "branches_stopped", "branches_pruned") if k in res}
    print(f"  result: {json.dumps(keep)}")
    print(f"  final text: {str(res.get('final_text', ''))[:300]!r}")
    print(f"  scheduler forks {f0['forks']} -> {f1['forks']}")
    got = None
    try:
        got = open(os.path.join(work, "fork.txt")).read().strip()
    except OSError:
        pass
    print(f"  fork.txt in the workspace: {got!r}")
    with open(os.path.join(a.out, "thoughtfork_result.json"), "w") as f:
        json.dump({"result": res, "trace": trace, "fork_txt": got}, f, indent=1)
    verdict("thoughtfork", res.get("status") == "done" and (res.get("thought_forks") or 0) >= 1 and f1["forks"] > f0["forks"],
            f"status {res.get('status')}, thought forks {res.get('thought_forks')}, branches {res.get('branches')}, fork.txt {got!r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="http://127.0.0.1:8188")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokens", type=int, default=160)             # per reply in the single-conversation checks
    ap.add_argument("--batch-tokens", type=int, default=40)        # per reply in the concurrent check
    ap.add_argument("--tools-reasoning", default="low")
    ap.add_argument("--tools-deadline", type=float, default=600)
    ap.add_argument("checks", nargs="*")
    a = ap.parse_args()
    a.server = a.server.rstrip("/")
    os.makedirs(a.out, exist_ok=True)
    s = stats(a.server)
    print(f"server: architecture {s['architecture']}, chat format {s['chat_format']}, default sampling {json.dumps(s['default_sampling'])}, "
          f"state seats {s['state_seats']}, places {s['places']}")
    todo = a.checks or ["smoke", "session", "concurrent", "cancel", "fork", "tools"]
    for name in todo:
        t0 = time.time()
        try:
            globals()["check_" + name](a)
        except Exception as e:  # a check that dies is a failure, the others still run
            import traceback
            traceback.print_exc()
            verdict(name, False, f"exception {e!r}")
        print(f"[{name}: {time.time() - t0:.0f} s]", flush=True)
    s = stats(a.server)
    print(f"server at the end: places used {s['places_used']}, live contexts {s['live_contexts']}, state seats {s['state_seats']}, state evictions "
          f"{s['seat_state_evictions']} + {s['idle_state_evictions']}, snapshot evictions {s['snapshot_evictions']}, sampled tokens {s['sampled_from_candidates']} from candidates / "
          f"{s['sampled_from_full_row']} from a whole row, chat {json.dumps(s['chat'])}")
    with open(os.path.join(a.out, "stats_end.json"), "w") as f:
        json.dump(s, f, indent=1)
    print(f"{'ALL PASSED' if not FAILS else 'FAILED: ' + ', '.join(FAILS)}")
    return len(FAILS)


if __name__ == "__main__":
    sys.exit(main())
