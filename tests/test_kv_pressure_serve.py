#!/usr/bin/env python3
"""KV-pressure eviction over HTTP, on the scripted engine (no GPU).
  tests/test_kv_pressure_serve.py <housho-serve-mock> <muse model.gguf> [port]
The incident's shape: fewer sessions than places, the pool nearly full of idle contexts, then a new session arrives."""
import concurrent.futures, json, os, subprocess, sys, tempfile, time, urllib.error, urllib.request

BIN, MODEL = sys.argv[1], sys.argv[2]
PORT = int(sys.argv[3]) if len(sys.argv) > 3 else 8197
URL = f"http://127.0.0.1:{PORT}"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
POOL = 20000
fails = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""), flush=True)
    if not ok:
        fails.append(name)


def http(path, body=None):
    req = urllib.request.Request(URL + path, None if body is None else json.dumps(body).encode(), {"content-type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def ask(sid, msgs, stream=False):
    code, text = http("/v1/chat/completions", {"session_id": sid, "messages": msgs, "max_tokens": 64, "stream": stream})
    return code, (text if stream else json.loads(text))


def msgs_of(tag, words=2500):
    return [{"role": "user", "content": f"{tag}: " + "alpha " * words}]


def stats():
    return json.loads(http("/v1/stats")[1])


def serve(extra):
    tmp = tempfile.mkdtemp()
    with open(tmp + "/replies.json", "w") as f:
        json.dump([{"match": "alpha", "text": " to=user<|message|>OK", "end": "<|eot|>"}], f)
    env = dict(os.environ, HOUSHO_CHAT_DATE="2026-12-24", HOUSHO_MOCK_REPLIES=tmp + "/replies.json",
               HOUSHO_MOCK_KV_POSITIONS=str(POOL), HOUSHO_SESSION_IDLE_S="3600", **extra)
    log = open(tmp + "/server.log", "w")
    p = subprocess.Popen([BIN, "--model", MODEL, "--seqs", "16", "--ctx-per-seq", "16384", "--snapshots", "2", "--port", str(PORT),
                          "--data", tmp + "/data", "--session-dir", tmp + "/sessions"], env=env, stdout=log, stderr=log)
    for _ in range(100):
        try:
            http("/v1/models")
            return p, tmp
        except OSError:
            time.sleep(0.3)
    raise SystemExit("server did not start: " + open(tmp + "/server.log").read()[-2000:])


def fill():
    """Idle sessions until no further one of this size fits; returns their replies."""
    held = {}
    for i in range(12):
        if stats()["kv_free_positions"] < 3000:
            break
        m = msgs_of(f"s{i}")
        code, r = ask(f"s{i}", m)
        if code != 200:
            break
        held[f"s{i}"] = m + [{"role": "assistant", "content": r["choices"][0]["message"]["content"]}]
    return held


# ---- off (the default): the failure as it happened
p, tmp = serve({})
try:
    held = fill()
    free = stats()["kv_free_positions"]
    check("off: pool nearly full with idle sessions below the place limit", free < 3000 and 1 < len(held) < 14, f"sessions={len(held)} free={free}")
    code, r = ask("new", msgs_of("new", 5000))
    check("off: a new session gets an explicit 503, not an empty answer", code == 503 and "KV cache is full" in r.get("error", ""), f"{code} {str(r)[:80]}")
    code, text = ask("new2", msgs_of("new2", 5000), stream=True)
    check("off: the stream carries the error", '"error"' in text and "KV cache is full" in text, text[-120:])
    cli = subprocess.run([sys.executable, ROOT + "/cli/housho_code.py", "--url", URL, "-p", "beta " * 5000], capture_output=True, text=True, timeout=60,
                         cwd=tmp, env=dict(os.environ, HOME=tmp))
    check("off: housho-code reports it", cli.returncode != 0 and "KV cache is full" in cli.stderr, f"rc={cli.returncode} {cli.stderr[-160:]!r}")
finally:
    p.terminate(), p.wait()

# ---- on
p, tmp = serve({"HOUSHO_KV_PRESSURE_LOW_PCT": "15", "HOUSHO_KV_PRESSURE_HIGH_PCT": "25", "HOUSHO_KV_PRESSURE_RESERVE": "3000"})
try:
    held = fill()
    for i in range(3):
        m = msgs_of(f"new{i}", 5000)
        code, r = ask(f"new{i}", m)
        check(f"on: new session {i} is answered", code == 200 and bool(r["choices"][0]["message"]["content"]), f"{code} {str(r)[:80]}")
    st = stats()
    check("on: idle sessions left by KV pressure, not by the place limit",
          st["chat"]["kv_pressure_evicted"] > 0 and st["chat"]["idle_sessions_evicted"] == 0, json.dumps(st["chat"])[:200])
    gone = next(iter(held))
    code, r = ask(gone, held[gone] + [{"role": "user", "content": "again"}])
    log = open(tmp + "/server.log").read()
    check("on: an evicted session is read back and continued in place",
          code == 200 and f"session {gone} read back from disk" in log and r["housho"]["context"] == "continued",
          f"{code} {r.get('housho', {}).get('context')}")
    # concurrent: resumes of evicted and held sessions beside newcomers, so that eviction and return race
    def one(i):
        if i % 2:
            sid = list(held)[i % len(held)]
            return ask(sid, held[sid] + [{"role": "user", "content": f"more {i}"}])[0]
        return ask(f"c{i}", msgs_of(f"c{i}", 1500))[0]
    with concurrent.futures.ThreadPoolExecutor(8) as ex:
        codes = list(ex.map(one, range(48)))
    check("on: 48 concurrent requests all answered", codes == [200] * 48, str({c: codes.count(c) for c in set(codes)}))
    st = stats()
    check("on: server alive, nothing busy left", p.poll() is None and st["chat"]["sessions_holding_a_context"] <= 14, json.dumps(st["chat"])[:120])
finally:
    p.terminate(), p.wait()

print(f"{len(fails)} failed")
sys.exit(1 if fails else 0)
