#!/usr/bin/env python3
"""The same prompts, greedy, one at a time, on two server binaries: the generated text must be identical.

    tests/same_output_check.py <housho-serve A> <housho-serve B> <model.gguf>

A check that a change meant to measure only (counters) did not change what is computed. One request at a time, so
that batch composition is the same on both sides; temperature 0. Exit status 0 only if every answer is identical."""
import json, os, subprocess, sys, tempfile, time, urllib.request
A, B, MODEL = sys.argv[1:4]
PORT = int(os.environ.get("PORT", 8096)); BASE = f"http://127.0.0.1:{PORT}"
PROMPTS = [("Explain in three sentences why a binary heap gives O(log n) insertion.", 200, "none"),
           ("Write a Python function that merges overlapping intervals, with a short docstring.", 400, "none"),
           ("A train leaves at 9:40 and arrives at 13:05 after two stops of 7 minutes each. How long was it moving? Think it through.", 700, "low"),
           ("List five failure modes of a cache that sits in front of a database, one line each.", 300, "none"),
           ("Prove that the sum of two odd integers is even, then give a counterexample to the claim that the product of two odd integers is even.", 900, "low")]
def call(path, body=None, timeout=600):
    req = urllib.request.Request(BASE + path, data=None if body is None else json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r: return json.loads(r.read())
def run(binary, tag):
    env = dict(os.environ, HOUSHO_MOE_GROUP="16", HOUSHO_NATIVE_BATCH="1024")
    p = subprocess.Popen([binary, "--model", MODEL, "--seqs", "8", "--ctx-per-seq", "16384", "--port", str(PORT), "--data", tempfile.mkdtemp(prefix=f"housho_same_{tag}_")],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
    try:
        for _ in range(240):
            try: call("/v1/stats", timeout=5); break
            except Exception:
                if p.poll() is not None: sys.exit(f"{binary} did not start")
                time.sleep(2)
        out = []
        for text, n, effort in PROMPTS:
            r = call("/v1/chat/completions", {"messages": [{"role": "user", "content": text}], "max_tokens": n, "temperature": 0, "reasoning_effort": effort})
            m = r["choices"][0]["message"]
            out.append((m.get("reasoning_content", ""), m["content"], r["usage"]["completion_tokens"]))
        return out
    finally:
        p.terminate(); p.wait(timeout=60)
a, b = run(A, "a"), run(B, "b")
bad = 0
for i, (x, y) in enumerate(zip(a, b)):
    same = x == y; bad += not same
    print(("SAME " if same else "DIFFERENT ") + f"prompt {i + 1}: {x[2]} tokens on A, {y[2]} on B")
print("ALL IDENTICAL" if not bad else f"{bad} of {len(a)} DIFFER")
sys.exit(1 if bad else 0)
