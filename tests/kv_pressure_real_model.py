#!/usr/bin/env python3
"""Real model: a session evicted by KV pressure and read back from disk answers as one that never left.
  CUDA_VISIBLE_DEVICES=<free gpu> tests/kv_pressure_real_model.py <housho-serve> [port]   (greedy, pool of 600 pages)"""
import json, os, subprocess, sys, tempfile, time, urllib.request
BIN = sys.argv[1]
PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 8431
URL = f"http://127.0.0.1:{PORT}"


def http(path, body=None):
    req = urllib.request.Request(URL + path, None if body is None else json.dumps(body).encode(), {"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


def ask(sid, msgs):
    r = http("/v1/chat/completions", {"session_id": sid, "messages": msgs, "max_tokens": 200, "temperature": 0, "top_k": 1, "reasoning_effort": "low"})
    return r["choices"][0]["message"], r["housho"]


FIRST = [{"role": "user", "content": "Here are inventory lines.\n" + "".join(f"item {i}: shelf {i * 7 % 101}, count {i * 13 % 97}\n" for i in range(500))
          + "What are the shelf and count of item 321?"}]
SECOND = {"role": "user", "content": "Now give shelf and count for items 45, 377 and 499, then add up the three counts."}

tmp = tempfile.mkdtemp()
env = dict(os.environ, HOUSHO_MUSE_KV_GLOBAL_PAGES="600", HOUSHO_KV_HOST_GIB="0", HOUSHO_SESSION_IDLE_S="3600",
           HOUSHO_KV_PRESSURE_LOW_PCT="15", HOUSHO_KV_PRESSURE_HIGH_PCT="25", HOUSHO_KV_PRESSURE_RESERVE="4096")
log = open(tmp + "/server.log", "w")
p = subprocess.Popen([BIN, "--seqs", "16", "--ctx-per-seq", "32768", "--snapshots", "2", "--port", str(PORT), "--host", "127.0.0.1",
                      "--data", tmp + "/data", "--session-dir", tmp + "/sessions"], env=env, stdout=log, stderr=log)
try:
    for _ in range(600):
        try:
            http("/v1/models")
            break
        except OSError:
            assert p.poll() is None, open(tmp + "/server.log").read()[-2000:]
            time.sleep(0.5)
    # control: never leaves
    a1, _ = ask("control", FIRST)
    a2, ai = ask("control", FIRST + [a1, SECOND])
    http_ok = ai["context"]
    # the same conversation, pushed out between the turns
    b1, _ = ask("victim", FIRST)
    n = 0
    while "session victim" not in open(tmp + "/server.log").read() and n < 14:
        ask(f"filler{n}", [{"role": "user", "content": f"Note {n}: " + "the quick brown fox jumps over the lazy dog. " * 500 + "Reply OK."}])
        n += 1
    text = open(tmp + "/server.log").read()
    evicted = "KV pressure: session victim" in text
    b2, bi = ask("victim", FIRST + [b1, SECOND])
    restored = "session victim read back from disk" in open(tmp + "/server.log").read()
    chat = http("/v1/stats")["chat"]
    checks = {"first turns equal": a1 == b1, "victim evicted by pressure": evicted, "victim read back": restored,
              "control continued": http_ok == "continued", "victim continued": bi["context"] == "continued",
              "second turns equal": a2 == b2, "answer not empty": bool(b2.get("content"))}
    for k, v in checks.items():
        print(("PASS " if v else "FAIL ") + k)
    print(f"fillers={n} kv_pressure_evicted={chat['kv_pressure_evicted']} log={tmp}/server.log")
    print("control:", a2.get("content", "")[:300])
    print("victim: ", b2.get("content", "")[:300])
    sys.exit(0 if all(checks.values()) else 1)
finally:
    p.terminate(), p.wait()
