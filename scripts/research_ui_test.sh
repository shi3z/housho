#!/bin/bash
# "Parallel Research" mode of the server on the CPU: housho-serve-mock (scripted engine) + the fixture corpus.
# Checks the HTTP interface (start, live state, report) and, when a Chrome binary is present, renders the page
# headless twice (while agents work, and with the finished report) into PNG files. No GPU; the model's behaviour is
# not involved (the replies are scripted from the corpus' own answer key).
#   scripts/research_ui_test.sh <muse model.gguf> [build dir] [server port] [corpus base port] [screenshot dir]
# SERVE_BIN=<housho-serve> runs the same against the real engine (a GPU slot: the caller waits for the temperature
# and bounds the time); the checks that depend on the scripted replies are then relaxed, and the answers are the
# model's own. AGENTS=<n> sets the number of research workers (default 6).
set -u
M=$1; B=${2:-build}; PORT=${3:-8197}; CP=${4:-18430}; SHOTS=${5:-}
W=$(cd "$(dirname "$0")/.." && pwd)
O=$(mktemp -d -p "${RESEARCH_TEST_TMP:-${TMPDIR:-/tmp}}")
PID=; CPID=; CHK=
trap 'kill $PID $CPID $CHK 2>/dev/null' EXIT TERM INT     # the server and the corpus never outlive this script
for p in $PORT $(seq $CP $((CP + 5))); do if (exec 3<>/dev/tcp/127.0.0.1/$p) 2>/dev/null; then echo "port $p is in use"; exit 2; fi; done
python3 -B "$W/benchmarks/research/corpus_server.py" --base-port $CP --questions "$O/meta.json" --latency 0.3,1.5 > "$O/corpus.log" 2>&1 &
CPID=$!
for i in $(seq 1 50); do grep -q "corpus server ready" "$O/corpus.log" 2>/dev/null && break; sleep 0.2; done
python3 -I - "$O/meta.json" "$O/replies.json" "$O/request.json" "${AGENTS:-6}" <<'PY'
import json, sys
meta = json.load(open(sys.argv[1]))
def call(marker, name, **args):
    s = " to=self<|message|>" + marker + "<|eom|><|start|>assistant to=" + name + "<|message|><atem:function_calls>\n<atem:invoke name=\"" + name + "\">\n"
    for k, v in args.items(): s += "<atem:parameter name=\"%s\">%s</atem:parameter>\n" % (k, v)
    return s + "</atem:invoke>\n</atem:function_calls>"
rules, plan = [], []
qs = [q for q in meta["questions"] if not q["pdf"]][:int(sys.argv[4])]
for q in qs:
    k = q["id"]; m = lambda i: "[%s step %d]" % (k, i)
    plan.append({"id": k, "instructions": q["instructions"]})
    rules.append({"match": "research worker `%s`" % k, "text": call(m(1), "web_fetch", url=q["station_url"]), "end": "<|eot|>"})
    rules.append({"match": m(1), "text": call(m(2), "web_fetch", url=q["sensor_url"]), "end": "<|eot|>"})
    rules.append({"match": m(2), "text": call(m(3), "evidence_add", url=q["station_url"], quote=q["station_quote"], fact="The primary gauge of %s is model %s." % (q["station"], q["answer_model"]), topic="primary gauge of station " + q["station"]), "end": "<|eot|>"})
    rules.append({"match": m(3), "text": call(m(4), "evidence_add", url=q["accuracy_url"], quote=q["accuracy_quote"], fact="Model %s has a rated accuracy of %s cm." % (q["answer_model"], q["answer_accuracy"]), topic="rated accuracy of " + q["answer_model"]), "end": "<|eot|>"})
    rules.append({"match": m(4), "text": " to=user<|message|>ANSWER: %s, rated accuracy +/- %s cm\nSOURCES: see the evidence store\nSTATUS: complete\nNOTES: none" % (q["answer_model"], q["answer_accuracy"]), "end": "<|eot|>"})
rep = "# Primary gauges of the stations\n\n" + "".join("- %s: model %s, rated accuracy +/- %s cm [E%d] [E%d]\n" % (q["station"], q["answer_model"], q["answer_accuracy"], 2 * i + 1, 2 * i + 2) for i, q in enumerate(qs))
rules.append({"match": "[Runtime: every research worker has reported", "text": " to=user<|message|>" + rep, "end": "<|eot|>"})
json.dump(rules, open(sys.argv[2], "w"))
json.dump({"goal": meta["goal"], "background_urls": meta["background_urls"], "plan": plan, "max_agents": len(plan), "share": "fork", "dedup": True}, open(sys.argv[3], "w"))
PY
ALLOW=""; for p in $(seq $CP $((CP + 5))); do ALLOW="$ALLOW --research-allow 127.0.0.1:$p"; done
REAL=0; [ -n "${SERVE_BIN:-}" ] && REAL=1
HOUSHO_MOCK_REPLIES=$O/replies.json HOUSHO_MOCK_STEP_MS=${STEP_MS:-60} "${SERVE_BIN:-$W/$B/housho-serve-mock}" --model "$M" --seqs 16 --ctx-per-seq 16384 --snapshots 2 --port $PORT --data "$O/data" $ALLOW > "$O/server.log" 2>&1 &
PID=$!
for i in $(seq 1 400); do curl -s -m 2 --noproxy '*' http://127.0.0.1:$PORT/v1/models > /dev/null && break; kill -0 $PID 2>/dev/null || break; sleep 0.3; done
CHROME=$(command -v google-chrome || command -v chromium || command -v chromium-browser || true)
shot() { [ -n "$CHROME" ] && [ -n "$SHOTS" ] && mkdir -p "$SHOTS" && timeout 60 "$CHROME" --headless=new --disable-gpu --no-first-run --user-data-dir="$O/chrome" --hide-scrollbars --window-size=1440,1500 --virtual-time-budget=3000 --screenshot="$SHOTS/$1" "http://127.0.0.1:$PORT/research?id=$2" > /dev/null 2>&1; }
python3 -I - "$PORT" "$O" "$REAL" <<'PY' &
import json, sys, time, urllib.request
port, out, real = sys.argv[1], sys.argv[2], sys.argv[3] == "1"
base = "http://127.0.0.1:%s" % port
op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
def get(path, data=None):
    req = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"} if data else {})
    with op.open(req, timeout=30) as r: return r.read().decode()
ok = True
def check(c, what):
    global ok; ok = ok and bool(c); print(("PASS " if c else "FAIL ") + what)
page = get("/research")
check("Parallel Research" in page and "<script>" in page and "http://" not in page.replace("http://www.w3.org", "") and "https://" not in page, "GET /research serves one self-contained page (no external resource)")
sid = json.loads(get("/v1/research", open(out + "/request.json", "rb").read()))["id"]
open(out + "/sid", "w").write(sid)
seen_wait = seen_url = seen_shared = False; d = {}
for i in range(1500 if real else 600):
    d = json.loads(get("/v1/research/" + sid))
    for a in d["agents"]:
        seen_wait |= a["state"] == "wait_io"; seen_url |= bool(a["fetching"])
        seen_shared |= a["role"] == "worker" and a["ctx_shared_tokens"] > 0
        if a["state"] == "wait_io" or a["evidence"] > 0: open(out + "/mid", "w").write("1")   # the first fetch: time for the screenshot of a running session
    if d["state"] in ("done", "error", "cancelled"): break
    time.sleep(0.2)
json.dump(d, open(out + "/final_state.json", "w"), indent=1)
n = len(json.load(open(out + "/request.json"))["plan"])
check(d["state"] == "done", "the session ends in state done (%s %s)" % (d["state"], d.get("error", "")))
check(len(d["agents"]) == n + 1 and all(a["assignment"] for a in d["agents"]), "every agent is listed with its assignment (%d agents)" % len(d["agents"]))
check(seen_wait and seen_url, "while a page is fetched the agent is shown in wait_io with the URL in flight")
check(seen_shared, "workers report context tokens shared with the lead (K/V sharing ratio)")
check((d["evidence_total"] >= n if real else d["evidence_total"] == 2 * n) and all(e["url"].startswith("http://127.0.0.1") for e in d["evidence"] if e["kind"] == "fact"), "evidence records, every fact with its URL (%d)" % d["evidence_total"])
check("## Sources" in d["report"] and ("[E" in d["report"] if real else "[E1]" in d["report"]) and "fetched" in d["report"], "the report is Markdown with a Sources section and citations")
check(d["web"]["http_requests_total"] > 0 and "util" in d["gpu"] and "share_ratio" in d["kv"], "web counters, GPU reading and K/V sharing are in the live state")
check(any(a["role"] == "worker" and a["ctx_shared_tokens"] > 0 for a in d["agents"]) and d["kv"]["share_ratio"] > 0, "the finished session still shows what its agents held and shared (ratio %.2f)" % d["kv"]["share_ratio"])
if real:
    print("real engine: state %s after %.0f s, %d agents, %d evidence records, K/V share ratio %.2f, GPU util %s %%, %s C, HTTP %d for %d fetches asked" % (
        d["state"], d["elapsed_s"], len(d["agents"]), d["evidence_total"], d["kv"]["share_ratio"], d["gpu"]["util"], d["gpu"]["temp"], d["web"]["http_requests_total"], d["web"]["logical_fetches"]))
    print(d["report"][:1200])
print("UI CHECK " + ("ALL PASSED" if ok else "FAILED"))
sys.exit(0 if ok else 1)
PY
CHK=$!
for i in $(seq 1 100); do [ -s "$O/sid" ] && break; sleep 0.1; done
for i in $(seq 1 600); do [ -s "$O/mid" ] && break; sleep 0.1; done
shot research_ui_running.png "$(cat "$O/sid" 2>/dev/null)"
wait $CHK; RC=$?
shot research_ui_done.png "$(cat "$O/sid" 2>/dev/null)"
[ -n "$SHOTS" ] && ls -la "$SHOTS"/*.png 2>/dev/null | awk '{print $5, $9}'
[ -z "$CHROME" ] && echo "no Chrome binary: rendering NOT verified"
kill $PID; wait $PID 2>/dev/null; kill $CPID; wait $CPID 2>/dev/null
[ $RC != 0 ] && { echo "--- server log"; tail -n 20 "$O/server.log"; }
[ -n "${KEEP_STATE:-}" ] && cp "$O/final_state.json" "$KEEP_STATE" 2>/dev/null
echo "output in $O"
exit $RC
