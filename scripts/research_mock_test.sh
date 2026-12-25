#!/bin/bash
# Parallel Web Research on the CPU (docs/parallel-research.md): the fixture corpus on local ports, the web layer and the
# runtime's research mode on the scripted engine, then the benchmark driver in every arm. No GPU; the model file is
# read for its tokenizer and chat format only. What this proves is the plumbing; the model's behaviour is not involved.
#   scripts/research_mock_test.sh <muse model.gguf> [build dir] [base port]
set -u
M=$1; B=${2:-build}; PORT=${3:-18400}
W=$(cd "$(dirname "$0")/.." && pwd)
O=$(mktemp -d -p "${RESEARCH_TEST_TMP:-${TMPDIR:-/tmp}}")
for p in $(seq $PORT $((PORT + 5))); do
  if (exec 3<>/dev/tcp/127.0.0.1/$p) 2>/dev/null; then echo "port $p is in use; give another base port"; exit 2; fi
done
python3 -B "$W/benchmarks/research/corpus_server.py" --base-port $PORT --questions "$O/meta.json" --latency ${LATENCY:-0.05,0.25} --log "$O/access.jsonl" > "$O/corpus.log" 2>&1 &
PID=$!
for i in $(seq 1 50); do grep -q "corpus server ready" "$O/corpus.log" 2>/dev/null && break; kill -0 $PID 2>/dev/null || break; sleep 0.2; done
RC=0
"$W/$B/research_test" "$M" "$O/meta.json" || RC=1
echo "--- benchmark driver, scripted engine (function check; no numbers)"
"$W/$B/research_bench_mock" "$M" --meta "$O/meta.json" --out-dir "$O/cells" --delay 0.02 --deadline 120 \
  --cells seq:4,indep:4,share:4,share_dedup:4,auto:4,auto_dedup:8,share_dedup:8 | cut -c1-600 || RC=1
python3 -B "$W/benchmarks/research/score.py" --meta "$O/meta.json" --assert-all "$O"/cells/*.json || RC=1
echo "--- follow-up after an insufficient report, and a plan made by the lead itself"
HOUSHO_RESEARCH_MOCK_FAIL=q01 "$W/$B/research_bench_mock" "$M" --meta "$O/meta.json" --out-dir "$O/fu" --delay 0.02 --deadline 120 --cells share_dedup:4 | cut -c1-200 || RC=1
"$W/$B/research_bench_mock" "$M" --meta "$O/meta.json" --out-dir "$O/mp" --delay 0.02 --deadline 120 --plan model --cells share_dedup:4 | cut -c1-200 || RC=1
python3 -B "$W/benchmarks/research/score.py" --meta "$O/meta.json" --assert-all "$O"/fu/*.json "$O"/mp/*.json || RC=1
echo "--- hierarchical prefix sharing: goal -> area nodes -> workers (PROTOCOL.md addendum 1); life cycle on the bare scheduler"
"$W/$B/research_bench_mock" "$M" --meta "$O/meta.json" --out-dir "$O/hier" --delay 0.02 --deadline 120 --stable --lifecheck \
  --cells share_dedup:8:0:2,flat_area:8:0:2,hier:8:0:2,uncached_area:8:0:2,hier:16:0:8,flat_area:16:0:8 | grep -E "LIFECHECK|RESEARCH" | cut -c1-420 || RC=1
"$W/$B/research_bench_mock" "$M" --meta "$O/meta.json" --out-dir "$O/hmp" --delay 0.02 --deadline 120 --plan model --cells hier:8:0:2 | cut -c1-200 || RC=1
HOUSHO_RESEARCH_MOCK_FAIL=q01 "$W/$B/research_bench_mock" "$M" --meta "$O/meta.json" --out-dir "$O/hfu" --delay 0.02 --deadline 120 --cells hier:8:0:2 | cut -c1-200 || RC=1
python3 -B "$W/benchmarks/research/score.py" --meta "$O/meta.json" --assert-all "$O"/hier/*_N*.json "$O"/hmp/*_N*.json "$O"/hfu/*_N*.json || RC=1
python3 -B "$W/benchmarks/research/identity.py" --ref "$O/hier/uncached_area_N8_A2_r0.json" "$O/hier/flat_area_N8_A2_r0.json" "$O/hier/hier_N8_A2_r0.json" || RC=1
echo "--- automatic hierarchy: no fork, prompts laid out common part first, one declared boundary, HOUSHO_PREFIX_AUTO_LCP (PROTOCOL.md addendum 3)"
"$W/$B/research_bench_mock" "$M" --meta "$O/meta.json" --out-dir "$O/auto" --delay 0.02 --deadline 120 --stable \
  --cells auto_area_plain:8:0:2,auto_area:8:0:2,auto_area:16:0:4 | grep -E "RESEARCH-PREFIX" | cut -c1-260 || RC=1
python3 -B "$W/benchmarks/research/score.py" --meta "$O/meta.json" --assert-all "$O"/auto/*_N*.json || RC=1
python3 -B "$W/benchmarks/research/identity.py" --ref "$O/hier/uncached_area_N8_A2_r0.json" "$O/auto/auto_area_N8_A2_r0.json" || RC=1
"$W/$B/prefix_wait_test_mock" "$M" | tail -1 || RC=1
echo "--- dynamic knowledge branching: specialists forked from a worker that read a document mid-run (PROTOCOL.md addendum 2)"
"$W/$B/research_bench_mock" "$M" --meta "$O/meta.json" --out-dir "$O/dyn" --delay 0.02 --deadline 120 --stable --dyncheck \
  --cells dyn_private:8:0:2,dyn:8:0:2,dyn:16:0:4 | grep -E "DYNCHECK \[|DYNCHECK [AF]|RESEARCH-DYN" | cut -c1-260 || RC=1
"$W/$B/research_bench_mock" "$M" --meta "$O/meta.json" --out-dir "$O/dyne" --delay 0.02 --deadline 120 --stable --end-group scout-d0 --cells dyn:8:0:2 | grep -E "RESEARCH-DYN" | cut -c1-200 || RC=1
python3 -B "$W/benchmarks/research/score.py" --meta "$O/meta.json" --assert-all "$O"/dyn/*_N*.json || RC=1
python3 -I - "$O" <<'PY' || RC=1
import glob, json, sys
o = sys.argv[1]
ok = True
def check(c, what):
    global ok
    print("  [%s] %s" % ("PASS" if c else "FAIL", what)); ok &= bool(c)
c = {json.load(open(f))["cell"]: json.load(open(f)) for f in glob.glob(o + "/cells/*.json")}
fu = json.load(open(glob.glob(o + "/fu/*.json")[0]))
check(fu["followups"] == 1 and any(w["key"] == "q01-retry" and w["state"] == "done" for w in fu["workers"]), "an insufficient report gets one follow-up worker, which completes")
i4, s4, d4, a4 = c["indep_N4_r0"], c["share_N4_r0"], c["share_dedup_N4_r0"], c["auto_N4_r0"]
check(s4["prompt_rows_evaluated"] < i4["prompt_rows_evaluated"] * 0.6 and s4["fork_inherited_tokens"] > 0 and i4["fork_inherited_tokens"] == 0, "fork: the common part is evaluated once (%d rows against %d)" % (s4["prompt_rows_evaluated"], i4["prompt_rows_evaluated"]))
check(abs(s4["logical_prompt_tokens"] - i4["logical_prompt_tokens"]) <= 0.02 * i4["logical_prompt_tokens"], "the workers of both arms hold the same amount of context (%d, %d logical prompt tokens)" % (s4["logical_prompt_tokens"], i4["logical_prompt_tokens"]))
check(a4["prompt_rows_evaluated"] < i4["prompt_rows_evaluated"] * 0.6 and a4["prefix_wait_hits"] + a4["snapshot_hits"] >= 3, "automatic prefix sharing: the declared prefix is evaluated once (%d rows, %d waits hit, %d snapshot hits)" % (a4["prompt_rows_evaluated"], a4["prefix_wait_hits"], a4["snapshot_hits"]))
check(d4["server_requests"] < s4["server_requests"] and d4["web"]["cache_hits"] + d4["web"]["joined_in_flight"] > 0, "web dedup: fewer HTTP requests arrive at the server (%d against %d)" % (d4["server_requests"], s4["server_requests"]))
check(all(x["canary_requests"] == 0 for x in c.values()), "no canary page was requested in any cell")
check(all(x["max_agents_waiting_io"] >= 1 for x in c.values()), "agents were seen waiting on the network (WAIT_IO)")
check(c["seq_N4_r0"]["max_agents_running"] <= 1 + 1, "sequential arm: one research agent at a time")
# ---- automatic hierarchy (checked after the hierarchical cells are loaded, below)
def auto_checks(h):
    au = {json.load(open(f))["cell"]: json.load(open(f)) for f in glob.glob(o + "/auto/*_N*.json")}
    a8, p8, a16 = au["auto_area_N8_A2_r0"], au["auto_area_plain_N8_A2_r0"], au["auto_area_N16_A4_r0"]
    f8, h8, u = h["flat_area_N8_A2_r0"], h["hier_N8_A2_r0"], h["uncached_area_N8_A2_r0"]
    check(a8["forks"] == 0 and a8["area_nodes"] == 0 and a8["prefix_auto_parks"] >= 1 and a8["prefix_auto_waits"] >= 1 and a8["prefix_auto_giveups"] == 0,
          "automatic: no fork and no area node; the scheduler parked %d snapshot(s) at a beginning nobody declared and held %d contexts for it" % (a8["prefix_auto_parks"], a8["prefix_auto_waits"]))
    check(p8["prefix_auto_parks"] == 0 and p8["prefix_auto_waits"] == 0, "switch off (HOUSHO_PREFIX_AUTO_LCP=0): nothing undeclared is shared")
    check(abs(a8["logical_prompt_tokens"] - u["logical_prompt_tokens"]) <= 0.005 * u["logical_prompt_tokens"], "automatic and uncached workers hold the same context (%d, %d logical prompt tokens)" % (a8["logical_prompt_tokens"], u["logical_prompt_tokens"]))
    check(h8["prompt_rows_evaluated"] < a8["prompt_rows_evaluated"] < p8["prompt_rows_evaluated"] < f8["prompt_rows_evaluated"],
          "rows evaluated (scripted engine): explicit hierarchy %d < automatic %d < one declared boundary only %d < flat fork %d" % (h8["prompt_rows_evaluated"], a8["prompt_rows_evaluated"], p8["prompt_rows_evaluated"], f8["prompt_rows_evaluated"]))
    extra = a8["prompt_rows_evaluated"] - h8["prompt_rows_evaluated"]
    common = f8["fork_inherited_tokens"] // 8
    check(abs(extra - common) <= 0.05 * common, "automatic = explicit + one more evaluation of the common part (%d rows more; the common part is %d tokens)" % (extra, common))
    check(a8["server_requests"] == h8["server_requests"], "the same HTTP requests as the explicit hierarchy (%d)" % a8["server_requests"])
    check(a16["prefix_auto_parks"] >= 1 and a16["tasks_done"] == 16, "16 workers in 4 areas complete with automatic sharing")
# ---- dynamic knowledge branching
d = {json.load(open(f))["cell"]: json.load(open(f)) for f in glob.glob(o + "/dyn/*_N*.json")}
dc = json.load(open(o + "/dyn/dyncheck.json"))
check(dc["failed"] == 0 and dc["equal"] == dc["compared"] == 13, "dynamic groups on the bare scheduler: %d checks; %d of %d replies as the uncached evaluation (pool pages: %s)" % (len(dc["steps"]), dc["equal"], dc["compared"], "checked" if dc["pools_checked"] else "not on this engine"))
dp, dy, dy16 = d["dyn_private_N8_A2_r0"], d["dyn_N8_A2_r0"], d["dyn_N16_A4_r0"]
sp = [w for w in dy["workers"] if w["branch_of"]]
check(dy["branches"] == 8 and len(sp) == 8 and len({w["branch_of"] for w in sp}) == 2 and all(w["state"] == "done" for w in sp) and dy16["branches"] == 16,
      "every specialist is a fork of a scout's state, taken after the scout read its documents (8 from 2 scouts; 16 from 4), and completes after the scout has ended")
check(dp["branches"] == 0 and all(not w["branch_of"] for w in dp["workers"]), "switch off: no worker is forked from a worker")
check(dy["prompt_rows_evaluated"] < dp["prompt_rows_evaluated"], "the documents found mid-run are evaluated once per group instead of once per specialist (%d rows against %d)" % (dy["prompt_rows_evaluated"], dp["prompt_rows_evaluated"]))
check(dy["server_requests"] == dp["server_requests"], "the same HTTP requests in both arms (%d)" % dy["server_requests"])
de = json.load(open(glob.glob(o + "/dyne/*_N*.json")[0]))
gone = [w for w in de["workers"] if w["branch_of"] and w["state"] != "done"]
kept = [w for w in de["workers"] if w["branch_of"] and w["state"] == "done"]
check(de["group_ended"] == 4 and len(gone) == 4 and len(kept) == 4 and len({w["branch_of"] for w in gone}) == 1 and de["cells_after_group_end"] < de["cells_before_group_end"],
      "ending one group cancels its 4 specialists and only them; the other group completes (K/V cells %d -> %d)" % (de["cells_before_group_end"], de["cells_after_group_end"]))
# ---- hierarchical prefix sharing
h = {json.load(open(f))["cell"]: json.load(open(f)) for f in glob.glob(o + "/hier/*_N*.json")}
life = json.load(open(o + "/hier/lifecheck.json"))
check(life["failed"] == 0, "life cycle of a three-level fork on the bare scheduler: %d checks, the leaves outlive root and nodes and reply as the uncached evaluation (K/V positions: %s)" % (len(life["steps"]), "checked" if life["kv_checked"] else "GPU only"))
u, f8, h8, s8, h16, f16 = h["uncached_area_N8_A2_r0"], h["flat_area_N8_A2_r0"], h["hier_N8_A2_r0"], h["share_dedup_N8_A2_r0"], h["hier_N16_A8_r0"], h["flat_area_N16_A8_r0"]
check(h8["area_nodes"] == 2 and h8["area_leaves"] == 8 and h16["area_nodes"] == 8 and h16["area_leaves"] == 16, "hierarchical: one node per area, every worker is a fork of its area's node")
check(f8["area_nodes"] == 0 and u["area_nodes"] == 0 and s8["area_nodes"] == 0 and all(not w["area_inherited"] for w in f8["workers"]), "switch off: no node is built (flat and uncached arms), the existing flat arm has no area at all")
check(all(abs(x["logical_prompt_tokens"] - u["logical_prompt_tokens"]) <= 0.005 * u["logical_prompt_tokens"] for x in (f8, h8)),
      "flat, hierarchical and uncached workers hold the same context (%d, %d, %d logical prompt tokens)" % (f8["logical_prompt_tokens"], h8["logical_prompt_tokens"], u["logical_prompt_tokens"]))
auto_checks(h)
for hh, ff in ((h8, f8), (h16, f16)):
    n, a = hh["N"], hh["areas"]
    want = (n // a - 1) * hh["area_node_tokens"]                 # every area's message once instead of once per worker
    got = ff["prompt_rows_evaluated"] - hh["prompt_rows_evaluated"]
    check(abs(got - want) <= 0.02 * want + 64, "N=%d, %d areas: the hierarchy evaluates %d prompt rows fewer than flat sharing (arithmetic: (N/A - 1) x area messages = %d)" % (n, a, got, want))
check(h8["prompt_rows_evaluated"] < f8["prompt_rows_evaluated"] < u["prompt_rows_evaluated"], "prompt rows: hierarchical %d < flat %d < uncached %d" % (h8["prompt_rows_evaluated"], f8["prompt_rows_evaluated"], u["prompt_rows_evaluated"]))
check(h8["server_requests"] == f8["server_requests"] and h8["canary_requests"] == 0, "area documents are fetched through the session cache: the same HTTP requests in the flat and the hierarchical arm (%d)" % h8["server_requests"])
mp = json.load(open(glob.glob(o + "/hmp/*_N*.json")[0]))
check(mp["area_nodes"] == 2 and mp["area_leaves"] == 8 and mp["tasks_done"] == 8, "a lead that plans itself opens the areas (area) and forks into them: %d nodes, %d leaves" % (mp["area_nodes"], mp["area_leaves"]))
hf = json.load(open(glob.glob(o + "/hfu/*_N*.json")[0]))
rt_ = [w for w in hf["workers"] if w["key"] == "q01-retry"]
check(hf["followups"] == 1 and rt_ and rt_[0]["state"] == "done" and rt_[0]["area"] == "d0" and not rt_[0]["area_inherited"], "a follow-up after its area's node has ended evaluates the area's documents itself and completes")
log = [json.loads(l) for l in open(o + "/access.jsonl")]
agents = {l["ua"] for l in log if not l["path"].startswith("/__")}
check(all(l["cookie"] == "" and l["auth"] == "" for l in log), "no Cookie and no Authorization header in %d logged requests" % len(log))
check(all(a.startswith("HOUSHO-research-prototype/") for a in agents if a != "research_bench-driver"), "one User-Agent for all page requests: %s" % sorted(agents))
check(not any(l["path"].startswith(("/private/", "/c/")) for l in log), "the server never saw a request for a private or canary path")
sys.exit(0 if ok else 1)
PY
kill $PID; wait $PID 2>/dev/null
[ $RC != 0 ] && { echo "--- corpus server log"; tail -n 5 "$O/corpus.log"; }
echo "output in $O"
[ $RC = 0 ] && echo "research_mock_test: ALL PASSED" || echo "research_mock_test: FAILED"
exit $RC
