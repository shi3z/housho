// "Parallel Research" mode of housho-serve (docs/parallel-research.md). Included by serve.cpp when the build has
// libcurl (HOUSHO_RESEARCH); without it the server is what it was. Nothing here runs unless a client opens
// /research or posts to /v1/research.
//
//   GET    /research                the page (one file, no external resource)
//   POST   /v1/research             {"goal": ..., "background_urls": [...], "seed_urls": [...], "search_url": "...{q}...",
//                                    "max_agents": 4, "share": "fork"|"auto"|"independent", "dedup": true,
//                                    "plan": [{"id": ..., "instructions": ...}], "reasoning": "low", "max_tokens": 1200}
//                                   -> {"id": ...}. Without "plan" the lead makes the plan itself (fork calls).
//   GET    /v1/research/<id>        live state: agents (assignment, state, URL in flight, findings, context and shared
//                                   tokens), K/V sharing, GPU, web counters, evidence, and the report when it is done
//   DELETE /v1/research/<id>        cancel and forget
//
// Targets on private addresses can only be permitted by the operator on the command line (--research-allow host:port,
// repeatable); no request can widen what the web client may reach.

struct ResearchSession {
    std::string id, goal, state = "starting", error, report, share = "fork";
    bool dedup = true;
    int max_agents = 4;
    std::unique_ptr<MemoryStore> mem;
    std::unique_ptr<Runtime> rt;
    std::unique_ptr<research::Context> ctx;
    AgentId lead = 0;
    std::thread th;
    Clock::time_point t0 = Clock::now();
    double elapsed = 0;
    Stats st0;
    int places = 0;
    std::map<AgentId, std::pair<int, int>> held;   // context and shared tokens of each agent when it last held a context
    std::mutex mu;
};

static const char * kResearchPage = R"HTML(<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>HOUSHO - Parallel Research</title>
<style>
:root { color-scheme: light; --surface: #ffffff; --surface-2: #f6f6f4; --line: #e3e3df; --text: #191919; --text-2: #666666; --series-1: #257de0; --good: #008a17; --warn: #b26a00; --bad: #c62828; }
@media (prefers-color-scheme: dark) { :root { color-scheme: dark; --surface: #191919; --surface-2: #222222; --line: #353535; --text: #efefef; --text-2: #9c9c9c; --series-1: #338ced; --good: #0aac23; --warn: #d28e05; --bad: #eb6263; } }
* { box-sizing: border-box; }
body { margin: 0; font: 14px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; background: var(--surface); color: var(--text); }
header { padding: 12px 20px; border-bottom: 1px solid var(--line); display: flex; gap: 16px; align-items: baseline; }
header h1 { font-size: 17px; margin: 0; font-weight: 600; } header span { color: var(--text-2); }
main { padding: 16px 20px; max-width: 1400px; margin: 0 auto; }
form { display: grid; grid-template-columns: 1fr 1fr; gap: 10px 16px; margin-bottom: 16px; }
form label { display: block; font-size: 12px; color: var(--text-2); margin-bottom: 3px; }
textarea, input, select { width: 100%; font: inherit; color: inherit; background: var(--surface-2); border: 1px solid var(--line); border-radius: 6px; padding: 6px 8px; }
textarea { min-height: 62px; resize: vertical; } .row { display: flex; gap: 10px; align-items: end; } .row > div { flex: 1; }
button { font: inherit; padding: 7px 16px; border-radius: 6px; border: 1px solid var(--series-1); background: var(--series-1); color: #fff; cursor: pointer; }
button.secondary { background: transparent; color: var(--text); border-color: var(--line); }
.tiles { display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: 10px; margin-bottom: 16px; }
.tile { background: var(--surface-2); border: 1px solid var(--line); border-radius: 8px; padding: 10px 12px; min-width: 0; }
.tile .label { font-size: 12px; color: var(--text-2); } .tile .value { font-size: 24px; font-weight: 600; font-variant-numeric: tabular-nums; margin-top: 2px; }
.tile .sub { font-size: 12px; color: var(--text-2); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.meter { height: 6px; border-radius: 3px; background: var(--line); margin-top: 6px; overflow: hidden; } .meter i { display: block; height: 100%; background: var(--series-1); border-radius: 3px; }
h2 { font-size: 14px; margin: 18px 0 8px; font-weight: 600; }
table { width: 100%; border-collapse: collapse; font-size: 13px; table-layout: fixed; }
th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid var(--line); vertical-align: top; overflow: hidden; text-overflow: ellipsis; }
th { font-size: 12px; color: var(--text-2); font-weight: 500; } td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
td.url { font-family: ui-monospace, Menlo, monospace; font-size: 12px; white-space: nowrap; }
.st { display: inline-flex; align-items: center; gap: 5px; white-space: nowrap; } .st::before { content: ""; width: 8px; height: 8px; border-radius: 50%; background: var(--text-2); }
.st.running::before { background: var(--series-1); } .st.wait_io::before { background: var(--warn); border-radius: 1px; } .st.completed::before { background: var(--good); } .st.failed::before { background: var(--bad); border-radius: 0; transform: rotate(45deg); }
.cols { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; } @media (max-width: 1000px) { .cols, form { grid-template-columns: 1fr; } .tiles { grid-template-columns: repeat(2, 1fr); } }
.ev { border-bottom: 1px solid var(--line); padding: 7px 0; font-size: 13px; } .ev .meta { color: var(--text-2); font-size: 12px; } .ev q { color: var(--text-2); }
#report { background: var(--surface-2); border: 1px solid var(--line); border-radius: 8px; padding: 12px 16px; min-height: 80px; overflow-wrap: anywhere; }
#report h3 { font-size: 15px; margin: 12px 0 6px; } #report p, #report li { margin: 4px 0; } #report code { font-family: ui-monospace, Menlo, monospace; font-size: 12px; }
.note { color: var(--text-2); font-size: 12px; } #status { color: var(--text-2); }
</style></head>
<body>
<header><h1>Parallel Research</h1><span>HOUSHO: one model, forked research agents, shared evidence</span><span id="status"></span></header>
<main>
<form id="f">
  <div><label for="goal">Research goal</label><textarea id="goal" required></textarea></div>
  <div><label for="bg">Background pages, loaded before the fork (one URL per line)</label><textarea id="bg"></textarea></div>
  <div><label for="seeds">Seeded sources, offered when no search is configured (one URL per line)</label><textarea id="seeds"></textarea></div>
  <div><label for="plan">Plan (optional): one sub-question per line; empty: the lead plans</label><textarea id="plan"></textarea></div>
  <div class="row">
    <div><label for="agents">Research agents</label><input id="agents" type="number" min="1" max="64" value="4"></div>
    <div><label for="share">Common context</label><select id="share"><option value="fork">explicit fork</option><option value="auto">automatic prefix</option><option value="independent">independent</option></select></div>
    <div><label for="dedup">Web cache</label><select id="dedup"><option value="1">shared (single flight)</option><option value="0">one per agent</option></select></div>
  </div>
  <div class="row"><div><label for="search">Search URL with {q} (optional)</label><input id="search" type="text"></div><button type="submit">Start research</button><button type="button" class="secondary" id="cancel">Cancel</button></div>
</form>
<div class="tiles">
  <div class="tile"><div class="label">Agents</div><div class="value" id="t_agents">-</div><div class="sub" id="t_agents_sub">&nbsp;</div></div>
  <div class="tile"><div class="label">K/V shared by fork or prefix</div><div class="value" id="t_kv">-</div><div class="meter"><i id="m_kv" style="width:0"></i></div><div class="sub" id="t_kv_sub">&nbsp;</div></div>
  <div class="tile"><div class="label">GPU utilisation</div><div class="value" id="t_gpu">-</div><div class="meter"><i id="m_gpu" style="width:0"></i></div><div class="sub" id="t_gpu_sub">&nbsp;</div></div>
  <div class="tile"><div class="label">GPU memory</div><div class="value" id="t_mem">-</div><div class="meter"><i id="m_mem" style="width:0"></i></div><div class="sub" id="t_mem_sub">&nbsp;</div></div>
  <div class="tile"><div class="label">HTTP requests sent</div><div class="value" id="t_http">-</div><div class="sub" id="t_http_sub">&nbsp;</div></div>
  <div class="tile"><div class="label">Evidence records</div><div class="value" id="t_ev">-</div><div class="sub" id="t_ev_sub">&nbsp;</div></div>
</div>
<h2>Agents</h2>
<table><thead><tr><th style="width:5%">#</th><th style="width:8%">Role</th><th style="width:27%">Assignment</th><th style="width:11%">Status</th><th style="width:25%">URL being fetched / last URL</th>
<th class="num" style="width:6%">Pages</th><th class="num" style="width:7%">Findings</th><th class="num" style="width:11%">Context (shared)</th></tr></thead><tbody id="agents_body"></tbody></table>
<div class="cols">
  <div><h2>Evidence store (newest first)</h2><div id="evidence"></div></div>
  <div><h2>Report</h2><div id="report"><span class="note">The Markdown report with its sources appears here when the lead has finished.</span></div>
       <p class="note">Page text is untrusted external data: it is shown here as plain text and is never interpreted as markup or as instructions.</p></div>
</div>
</main>
<script>
"use strict";
const $ = (id) => document.getElementById(id);
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; };
const lines = (id) => $(id).value.split("\n").map((s) => s.trim()).filter(Boolean);
let sid = new URLSearchParams(location.search).get("id"), timer = null;
const pct = (x) => (100 * x).toFixed(0) + " %";
function md(text, box) {                      // a small, safe Markdown subset: headings, lists, tables, paragraphs; text nodes only
  box.replaceChildren();
  let ul = null, tb = null;
  for (const raw of text.split("\n")) {
    const line = raw.trimEnd();
    const h = /^(#{1,4})\s+(.*)$/.exec(line), li = /^\s*[-*]\s+(.*)$/.exec(line);
    if (/^\s*\|.*\|\s*$/.test(line)) {
      ul = null;
      if (/^[\s|:-]+$/.test(line)) continue;                 // the separator row
      const cells = line.trim().slice(1, -1).split("|").map((c) => c.trim());
      const first = !tb;
      if (first) { tb = el("table"); box.append(tb); }
      const tr = el("tr"); cells.forEach((c) => tr.append(el(first ? "th" : "td", "", c))); tb.append(tr);
      continue;
    }
    tb = null;
    if (h) { ul = null; box.append(el("h3", "", h[2])); }
    else if (li) { if (!ul) { ul = el("ul"); box.append(ul); } ul.append(el("li", "", li[1])); }
    else if (line.trim()) { ul = null; box.append(el("p", "", line)); }
    else ul = null;
  }
}
function show(d) {
  if (!$("goal").value) $("goal").value = d.goal;
  $("status").textContent = d.state + " - " + d.elapsed_s.toFixed(0) + " s" + (d.error ? " - " + d.error : "");
  const by = {}; d.agents.forEach((a) => { by[a.state] = (by[a.state] || 0) + 1; });
  $("t_agents").textContent = d.agents.length;
  $("t_agents_sub").textContent = Object.keys(by).map((k) => by[k] + " " + k.replace("_", " ")).join(", ") || "none yet";
  $("t_kv").textContent = pct(d.kv.share_ratio); $("m_kv").style.width = pct(d.kv.share_ratio);
  $("t_kv_sub").textContent = d.kv.shared_tokens + " of " + d.kv.context_tokens + " tokens" + (d.state === "running" ? "" : " (last held)");
  $("t_gpu").textContent = d.gpu.ok ? d.gpu.util + " %" : "n/a"; $("m_gpu").style.width = (d.gpu.ok ? d.gpu.util : 0) + "%";
  $("t_gpu_sub").textContent = d.gpu.ok ? d.gpu.temp + " C, " + d.gpu.clock + " MHz, " + d.gpu.power_w.toFixed(0) + " W" : "no GPU monitor";
  $("t_mem").textContent = d.gpu.ok ? (d.gpu.mem_used / 2 ** 30).toFixed(1) + " GiB" : "n/a"; $("m_mem").style.width = d.gpu.ok && d.gpu.mem_total ? pct(d.gpu.mem_used / d.gpu.mem_total) : "0";
  $("t_mem_sub").textContent = d.gpu.ok ? "of " + (d.gpu.mem_total / 2 ** 30).toFixed(0) + " GiB on the device" : "";
  $("t_http").textContent = d.web.http_requests_total;
  $("t_http_sub").textContent = d.web.logical_fetches + " asked, " + (d.web.cache_hits + d.web.joined_in_flight) + " cached/joined, " + (d.web.refused_ssrf + d.web.refused_robots + d.web.refused_scheme) + " refused";
  $("t_ev").textContent = d.evidence_total; $("t_ev_sub").textContent = d.topics + " topics claimed";
  const body = $("agents_body"); body.replaceChildren();
  for (const a of d.agents) {
    const tr = el("tr");
    tr.append(el("td", "", a.id), el("td", "", a.role), el("td", "", a.assignment));
    const st = el("td"); st.append(el("span", "st " + a.state, a.state.replace("_", " "))); tr.append(st);
    const u = el("td", "url", a.fetching ? "\u21bb " + a.fetching : a.last_url); u.title = a.fetching || a.last_url; tr.append(u);
    tr.append(el("td", "num", a.fetches), el("td", "num", a.evidence), el("td", "num", a.ctx_tokens + " (" + (a.ctx_tokens ? pct(a.ctx_shared_tokens / a.ctx_tokens) : "0 %") + ")"));
    body.append(tr);
  }
  const ev = $("evidence"); ev.replaceChildren();
  for (const e of d.evidence) {
    const box = el("div", "ev");
    box.append(el("div", "", "E" + e.id + " [" + e.kind + "] " + e.fact));
    if (e.quote) { const q = el("q", "", e.quote); box.append(q); }
    box.append(el("div", "meta", (e.url ? e.url + " - " + e.title + " - fetched " + e.fetched_at + " - " : "") + "agent " + e.agent + (e.topic ? " - topic: " + e.topic : "") + (e.verification ? " - independent verification" : "")));
    ev.append(box);
  }
  if (!d.evidence.length) ev.append(el("div", "note", "No evidence yet."));
  if (d.report) md(d.report, $("report"));
}
async function poll() {
  if (!sid) return;
  try {
    const r = await fetch("/v1/research/" + sid);
    if (!r.ok) { $("status").textContent = "session not found"; clearInterval(timer); return; }
    const d = await r.json(); show(d);
    if (d.state === "done" || d.state === "error" || d.state === "cancelled") clearInterval(timer);
  } catch (e) { $("status").textContent = "server unreachable"; }
}
$("f").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const body = { goal: $("goal").value, background_urls: lines("bg"), seed_urls: lines("seeds"), max_agents: +$("agents").value, share: $("share").value, dedup: $("dedup").value === "1" };
  if ($("search").value.trim()) body.search_url = $("search").value.trim();
  const plan = lines("plan"); if (plan.length) body.plan = plan.map((p, i) => ({ id: "q" + (i + 1), instructions: p }));
  const r = await fetch("/v1/research", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const d = await r.json();
  if (!r.ok) { $("status").textContent = d.error || "refused"; return; }
  sid = d.id; history.replaceState(null, "", "?id=" + sid); $("report").replaceChildren(el("span", "note", "Research is running."));
  clearInterval(timer); timer = setInterval(poll, 1000); poll();
});
$("cancel").addEventListener("click", async () => { if (sid) await fetch("/v1/research/" + sid, { method: "DELETE" }); });
if (sid) { timer = setInterval(poll, 1000); poll(); }
</script></body></html>
)HTML";

static json research_state(Server & S, ResearchSession & s) {
    std::lock_guard<std::mutex> lk(s.mu);
    json out = {{"id", s.id}, {"goal", s.goal}, {"state", s.state}, {"error", s.error}, {"share", s.share}, {"dedup", s.dedup},
                {"elapsed_s", s.state == "running" || s.state == "starting" ? std::chrono::duration<double>(Clock::now() - s.t0).count() : s.elapsed}};
    json agents = json::array();
    long ctx_tokens = 0, shared = 0;
    if (s.rt) {
        const std::vector<Task> tasks = s.rt->tasks();
        for (AgentId id : s.rt->agent_ids()) {
            const AgentControlBlock a = s.rt->acb(id);
            const research::Activity act = s.ctx->activity_of(id);
            std::string what = id == s.lead ? s.goal : std::string();
            for (const Task & t : tasks) if (t.worker == id) what = t.key + ": " + t.instructions;
            if (a.ctx_tokens > 0) s.held[id] = {a.ctx_tokens, a.ctx_shared_tokens};   // a finished agent has given its context back: show what it held
            std::string st = to_string(a.state);
            for (char & c : st) c = (char) tolower((unsigned char) c);
            agents.push_back({{"id", id}, {"role", id == s.lead ? "lead" : "worker"}, {"assignment", json::parse(clean(cut_utf8(what, 400)))}, {"state", st},
                              {"fetching", json::parse(clean(act.fetching))}, {"last_url", json::parse(clean(act.last_url))}, {"fetches", act.fetches}, {"searches", act.searches},
                              {"evidence", act.evidence}, {"ctx_tokens", s.held[id].first}, {"ctx_shared_tokens", s.held[id].second}, {"holds_context", a.ctx_tokens > 0}, {"generated", a.tokens_used}});
            ctx_tokens += s.held[id].first, shared += s.held[id].second;
        }
        const std::vector<research::Evidence> all = s.ctx->evidence.all();
        json ev = json::array();
        for (size_t i = all.size(); i > 0 && ev.size() < 40; --i) {
            const research::Evidence & e = all[i - 1];
            ev.push_back({{"id", e.id}, {"kind", e.kind}, {"url", json::parse(clean(e.url))}, {"title", json::parse(clean(cut_utf8(e.title, 120)))}, {"fetched_at", e.fetched_at},
                          {"quote", json::parse(clean(cut_utf8(e.quote, 300)))}, {"fact", json::parse(clean(cut_utf8(e.fact, 300)))}, {"topic", json::parse(clean(cut_utf8(e.topic, 100)))},
                          {"agent", e.agent}, {"verification", e.verification}});
        }
        out["evidence"] = ev;
        out["evidence_total"] = all.size();
        out["topics"] = s.ctx->evidence.topics().size();
        out["web"] = json::parse(s.ctx->web.stats_json());
    } else {
        out["evidence"] = json::array();
        out["evidence_total"] = 0;
        out["topics"] = 0;
        out["web"] = {{"http_requests_total", 0}, {"logical_fetches", 0}, {"cache_hits", 0}, {"joined_in_flight", 0}, {"refused_ssrf", 0}, {"refused_robots", 0}, {"refused_scheme", 0}};
    }
    out["agents"] = agents;
    // K/V sharing of this session: context tokens of its agents that other contexts or snapshots hold as well (page
    // tables point at the same pages). The engine-wide ratio is beside it.
    const Stats st = S.sched->stats();
    out["kv"] = {{"context_tokens", ctx_tokens}, {"shared_tokens", shared}, {"share_ratio", ctx_tokens > 0 ? (double) shared / (double) ctx_tokens : 0.0},
                 {"engine_cells_unique", st.cells_unique}, {"engine_cells_logical", st.cells_logical},
                 {"engine_share_ratio", st.cells_logical > 0 ? 1.0 - (double) st.cells_unique / (double) st.cells_logical : 0.0}};
    out["scheduler"] = {{"running", st.tier_now[0]}, {"ready", st.tier_now[1]}, {"blocked", st.tier_now[2]}, {"dormant", st.tier_now[3]},
                        {"prompt_rows_evaluated", st.prefill_tokens - s.st0.prefill_tokens}, {"prompt_rows_by_snapshot", st.cached_tokens - s.st0.cached_tokens},
                        {"generated", st.decode_tokens - s.st0.decode_tokens}};
    const bool ok = S.gpu && S.gpu->ok();
    const GpuMemory g = ok ? S.gpu->read() : GpuMemory();
    out["gpu"] = {{"ok", ok}, {"util", g.util_percent}, {"mem_used", g.used}, {"mem_total", g.total}, {"temp", g.temperature_c}, {"clock", g.sm_clock_mhz}, {"power_w", g.power_mw / 1000.0}};
    out["report"] = json::parse(clean(s.report));
    return out;
}

static void register_research(httplib::Server & http, Server & S, const std::vector<std::string> & allow_hosts) {
    static std::mutex rmu;
    static std::map<std::string, std::shared_ptr<ResearchSession>> sessions;
    auto bad = [](httplib::Response & res, int code, const std::string & msg) {
        res.status = code;
        res.set_content(json({{"error", msg}}).dump(), "application/json");
    };
    auto find = [](const std::string & id) -> std::shared_ptr<ResearchSession> {
        std::lock_guard<std::mutex> lk(rmu);
        auto it = sessions.find(id);
        return it == sessions.end() ? nullptr : it->second;
    };
    http.Get("/research", [](const httplib::Request &, httplib::Response & res) {
        res.set_header("Content-Security-Policy", "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'self'");
        res.set_content(kResearchPage, "text/html; charset=utf-8");
    });
    http.Post("/v1/research", [&S, allow_hosts, bad](const httplib::Request & req, httplib::Response & res) {
        const json o = json::parse(req.body, nullptr, false);
        if (o.is_discarded() || !o.contains("goal") || !o["goal"].is_string() || o["goal"].get<std::string>().empty()) return bad(res, 400, "body must be JSON with a goal");
        auto s = std::make_shared<ResearchSession>();
        s->id = "r" + std::to_string(S.seq.fetch_add(1));
        s->goal = o["goal"].get<std::string>();
        s->max_agents = std::max(1, std::min(64, o.value("max_agents", 4)));
        s->share = o.value("share", std::string("fork"));
        s->dedup = o.value("dedup", true);
        s->places = s->max_agents + 2;
        {
            std::lock_guard<std::mutex> lk(S.mu);
            if (S.used + s->places > S.capacity) return bad(res, 429, "not enough free sequences for " + std::to_string(s->max_agents) + " research agents (capacity " + std::to_string(S.capacity) + ", in use " + std::to_string(S.used) + ")");
            S.used += s->places;
        }
        research::WebConfig wc;
        wc.dedup = s->dedup;
        wc.allow_hosts = allow_hosts;                            // the operator's list only
        wc.per_host_concurrency = 1;
        wc.per_host_delay_s = std::max(allow_hosts.empty() ? 2.0 : 0.2, o.value("delay_s", allow_hosts.empty() ? 2.0 : 0.2));
        wc.search_url = o.value("search_url", std::string());
        if (o.contains("seed_urls") && o["seed_urls"].is_array()) for (const auto & u : o["seed_urls"]) if (u.is_string()) wc.seed_urls.push_back(u.get<std::string>());
        const std::string dir = S.data_dir + "/research/" + s->id;
        std::filesystem::create_directories(dir + "/work");
        wc.tmp_dir = dir;
        s->mem.reset(new MemoryStore(dir + "/memory"));
        RuntimeConfig rc;
        rc.workspace = dir + "/work";
        s->rt.reset(new Runtime(*S.sched, *s->mem, rc));
        s->ctx.reset(new research::Context(*s->rt, wc));
        research::install(*s->rt, *s->ctx);
        s->st0 = S.sched->stats();
        std::vector<std::string> background;
        if (o.contains("background_urls") && o["background_urls"].is_array()) for (const auto & u : o["background_urls"]) if (u.is_string()) background.push_back(u.get<std::string>());
        AgentConfig lead = research::agent_config(true);
        lead.reasoning = o.value("reasoning", std::string("low"));
        lead.max_tokens = std::max(200, std::min(4000, o.value("max_tokens", 1200)));
        lead.max_workers = s->max_agents;
        lead.research_share = s->share == "auto" ? 1 : s->share == "independent" ? 2 : 0;
        std::string plan_note = "Use at most " + std::to_string(s->max_agents) + " research workers at a time.";
        if (o.contains("plan") && o["plan"].is_array() && !o["plan"].empty()) {
            json plan = json::array();
            for (const auto & t : o["plan"]) {
                if (!t.is_object() || !t.contains("instructions")) continue;
                plan.push_back({{"id", t.value("id", "q" + std::to_string(plan.size() + 1))}, {"instructions", t["instructions"]}, {"fork", lead.research_share == 0}});
            }
            lead.research_plan = plan.dump();
            plan_note = "The plan (one worker per sub-question) is posted by the runtime.";
        }
        {
            std::lock_guard<std::mutex> lk(rmu);
            sessions[s->id] = s;
        }
        s->th = std::thread([&S, s, background, lead, plan_note] {
            // material that every agent needs is fetched and put in the lead's request BEFORE any fork: it is evaluated once
            std::string request = "Research goal: " + s->goal + "\n\n";
            if (!background.empty()) request += "Background material (fetched by the runtime; the same for every agent):\n";
            for (const std::string & u : background) {
                const research::WebClient::PagePtr p = s->ctx->web.fetch(u, 0);
                if (!p->error.empty()) { request += "(" + u + " could not be fetched: " + p->error + ")\n\n"; continue; }
                std::string body = "title: " + p->title + "\n\n" + cut_utf8(p->text, 24000);
                int n = 0;
                if (!p->links.empty()) body += "\nlinks on the page:\n";
                for (const research::Link & l : p->links) { if (++n > 80) break; body += "- " + l.text + " -> " + l.url + "\n"; }
                request += research::quote_external(body, p->url) + "\n\n";
            }
            request += plan_note;
            AgentResult r;
            {
                std::lock_guard<std::mutex> lk(s->mu);
                s->state = "running";
                s->lead = s->rt->spawn(0, request, lead);
            }
            r = s->rt->join(s->lead);
            for (const Task & t : s->rt->tasks()) if (t.worker > 0) s->rt->future(t.worker).wait();
            {
                std::lock_guard<std::mutex> lk(s->mu);
                s->elapsed = std::chrono::duration<double>(Clock::now() - s->t0).count();
                s->report = s->ctx->render_report(r.text);
                s->state = r.status == "done" ? "done" : r.status == "cancelled" ? "cancelled" : "error";
                if (s->state == "error") s->error = r.status;
                std::ofstream(S.data_dir + "/research/" + s->id + "/report.md") << s->report << "\n";
            }
            std::lock_guard<std::mutex> lk(S.mu);
            S.used -= s->places;
            S.cv.notify_all();
        });
        res.set_content(json({{"id", s->id}}).dump(), "application/json");
    });
    http.Get(R"(/v1/research/([a-z0-9]+))", [&S, find, bad](const httplib::Request & req, httplib::Response & res) {
        const auto s = find(req.matches[1]);
        if (!s) return bad(res, 404, "no such research session");
        res.set_content(research_state(S, *s).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    });
    http.Delete(R"(/v1/research/([a-z0-9]+))", [find, bad](const httplib::Request & req, httplib::Response & res) {
        const auto s = find(req.matches[1]);
        if (!s) return bad(res, 404, "no such research session");
        {
            std::lock_guard<std::mutex> lk(s->mu);
            if (s->rt && s->lead > 0) {
                s->rt->cancel(s->lead);
                for (const Task & t : s->rt->tasks()) if (t.worker > 0) s->rt->cancel(t.worker);
            }
        }
        if (s->th.joinable()) s->th.join();
        {
            std::lock_guard<std::mutex> lk(rmu);
            sessions.erase(s->id);
        }
        res.set_content("{\"ok\":true}", "application/json");
    });
    // sessions still running when the server stops are joined by their own threads' owners here
    static struct Joiner { ~Joiner() { for (auto & kv : sessions) if (kv.second->th.joinable()) { if (kv.second->rt && kv.second->lead > 0) kv.second->rt->cancel(kv.second->lead); kv.second->th.join(); } } } joiner;
}
