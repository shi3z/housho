// Parallel Web Research benchmark driver (benchmarks/research/PROTOCOL.md, docs/parallel-research.md).
//
//   research_bench <model.gguf> --meta meta.json --cells arm:N[:rep][,arm:N...] --out-dir DIR
//                  [--max-tokens 1200] [--reasoning low] [--delay 0.2] [--deadline 900] [--plan given|model] [--ctx 16384]
//
// meta.json is written by corpus_server.py (the fixed corpus it serves, the questions and their known answers).
// A cell = one research session: a lead and N research workers, one question per worker (the first N questions).
// One model load; every cell has a scheduler, a runtime, a memory store and a web client of its own.
//
// Arms:
//   seq          (a) one research agent at a time, the N questions one after the other; nothing shared
//   indep        (b) N agents at once; each submits the common part itself, declares no prefix, has its own web cache
//   share        (c) N agents forked from the lead's preloaded context (explicit fork); own web caches
//   share_dedup  (d) as (c) with one web cache for the session (single flight, cache, content hash)
//   auto         automatic prefix sharing instead of the fork: workers declare the common part as their prefix
//                (run with HOUSHO_PREFIX_WAIT=1); own web caches
//   auto_dedup   as auto with the shared web cache
// The workers of every arm hold the same token sequence up to their first generated token (same system turn, request,
// brief) and the same sampling settings and seeds.
//
// Output: one RESEARCH line per cell and <out-dir>/<cell>.json with the workers' reports, the evidence store, the
// web client's and the corpus server's request counts and a time series (scheduler tiers, K/V sharing, GPU). The
// per-cell files hold model output: they stay outside tracked paths; score.py turns them into the committed table.
#include "housho/chat_format.h"
#include "housho/engine.h"
#include "housho/research.h"
#include "housho/telemetry.h"
#ifdef HOUSHO_RESEARCH_MOCK
#include "housho/engine_mock.h"
#endif

#include <curl/curl.h>
#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <thread>

using namespace housho;
using json = nlohmann::json;
using SteadyClock = std::chrono::steady_clock;

static double since(SteadyClock::time_point t) { return std::chrono::duration<double>(SteadyClock::now() - t).count(); }
static std::string slurp(const std::string & p) { std::ifstream f(p); std::stringstream s; s << f.rdbuf(); return s.str(); }

static size_t sink(char * p, size_t a, size_t b, void * ud) { ((std::string *) ud)->append(p, a * b); return a * b; }
static std::string http_local(const std::string & url) {        // the corpus server's own counters (loopback, the driver's request)
    std::string out;
    CURL * c = curl_easy_init();
    curl_easy_setopt(c, CURLOPT_URL, url.c_str());
    curl_easy_setopt(c, CURLOPT_WRITEFUNCTION, sink);
    curl_easy_setopt(c, CURLOPT_WRITEDATA, &out);
    curl_easy_setopt(c, CURLOPT_TIMEOUT, 10L);
    curl_easy_setopt(c, CURLOPT_NOPROXY, "*");
    curl_easy_setopt(c, CURLOPT_USERAGENT, "research_bench-driver");
    curl_easy_perform(c);
    curl_easy_cleanup(c);
    return out;
}

struct Cell { std::string arm; int N = 0, rep = 0; };
struct Opt { int max_tokens = 1200, ctx = 16384; std::string reasoning = "low", plan = "given"; double delay = 0.2, deadline = 900; int followups = 1; };

#ifdef HOUSHO_RESEARCH_MOCK
// Scripted "model" (function check of the driver, the runtime's research mode and the web layer; no numbers).
static mock::Reply scripted(const json & meta, const std::string & prompt) {
    mock::Reply r;
    r.end = "<|eot|>";
    auto call = [](const std::string & name, std::initializer_list<std::pair<const char *, std::string>> args) {
        std::string s = " to=" + name + "<|message|><atem:function_calls>\n<atem:invoke name=\"" + name + "\">\n";
        for (const auto & a : args) s += std::string("<atem:parameter name=\"") + a.first + "\">" + a.second + "</atem:parameter>\n";
        return s + "</atem:invoke>\n</atem:function_calls>";
    };
    auto count_from = [&](const std::string & sub, size_t from) {
        int n = 0;
        for (size_t p = prompt.find(sub, from); p != std::string::npos; p = prompt.find(sub, p + sub.size())) n++;
        return n;
    };
    const std::string tag = "research worker `";
    const size_t w = prompt.rfind(tag);
    if (w == std::string::npos) {
        // the lead
        if (prompt.find("[Runtime: every research worker has reported") != std::string::npos || prompt.find("[results from your research workers]") != std::string::npos) {
            std::string rep = "# Report\n\n";
            int n = 0;
            for (size_t p = prompt.find("SOURCES: E"); p != std::string::npos && n < 200; p = prompt.find("SOURCES: E", p + 1), ++n) {
                const size_t e = prompt.find('\n', p);
                rep += "- finding " + std::to_string(n + 1) + " [" + prompt.substr(p + 9, e - p - 9) + "]\n";
            }
            r.text = " to=user<|message|>" + rep;
            return r;
        }
        // model-planned mode: one fork per station named in the request ("PLAN: qNN=Station; ...")
        const size_t pl = prompt.rfind("Stations to cover:");
        if (pl != std::string::npos && count_from("<|start|>assistant", pl) <= 1) {
            std::string calls;
            for (const auto & q : meta["questions"]) {
                const std::string st = q["station"].get<std::string>();
                if (prompt.find(" " + st, pl) == std::string::npos) continue;
                calls += (calls.empty() ? "" : "<|eom|><|start|>assistant") + call("fork", {{"id", q["id"].get<std::string>()}, {"do", q["instructions"].get<std::string>()}});
            }
            r.text = calls;
            return r;
        }
        r.text = call("yield", {});
        return r;
    }
    const size_t k0 = w + tag.size(), k1 = prompt.find('`', k0);
    std::string key = prompt.substr(k0, k1 - k0);
    const bool retry = key.size() > 6 && key.compare(key.size() - 6, 6, "-retry") == 0;
    if (retry) key.resize(key.size() - 6);
    const json * q = nullptr;
    for (const auto & x : meta["questions"]) if (x["id"] == key) q = &x;
    if (!q) { r.text = " to=user<|message|>ANSWER: unknown\nSOURCES: none\nSTATUS: failed\nNOTES: unknown assignment"; return r; }
    if (!q->contains("station_url")) {                           // a live meta file on the scripted engine: one fetch, then a report (plumbing only)
        if (count_from("<|start|>assistant", w) <= 1 && q->contains("mock_url")) r.text = call("web_fetch", {{"url", (*q)["mock_url"].get<std::string>()}});
        else r.text = " to=user<|message|>ANSWER: unknown\nSOURCES: none\nSTATUS: complete\nNOTES: scripted engine, nothing was read";
        return r;
    }
    const char * fail = getenv("HOUSHO_RESEARCH_MOCK_FAIL");
    if (fail && key == fail && !retry) { r.text = " to=user<|message|>ANSWER: unknown\nSOURCES: none\nSTATUS: insufficient\nNOTES: the first source was not reachable"; return r; }
    const int step = count_from("<|start|>assistant", w);        // generation prompts since the brief: 1 at the first turn
    const bool pdf = (*q)["pdf"].get<bool>();
    std::vector<std::string> seq = {"claim", "station", "sensor"};
    if (pdf) seq.push_back("pdf");
    seq.insert(seq.end(), {"ev1", "ev2", "final"});
    const std::string what = seq[(size_t) std::min<int>(std::max(1, step), (int) seq.size()) - 1];
    if (what == "claim") r.text = call("topic_claim", {{"topic", "primary gauge of station " + (*q)["station"].get<std::string>()}});
    else if (what == "station") r.text = call("web_fetch", {{"url", (*q)["station_url"].get<std::string>()}});
    else if (what == "sensor") r.text = call("web_fetch", {{"url", (*q)["sensor_url"].get<std::string>()}});
    else if (what == "pdf") r.text = call("web_fetch", {{"url", (*q)["accuracy_url"].get<std::string>()}});
    else if (what == "ev1") r.text = call("evidence_add", {{"url", (*q)["station_url"].get<std::string>()}, {"quote", (*q)["station_quote"].get<std::string>()},
                                                          {"fact", "The primary gauge of " + (*q)["station"].get<std::string>() + " is model " + (*q)["answer_model"].get<std::string>() + "."},
                                                          {"topic", "primary gauge of station " + (*q)["station"].get<std::string>()}});
    else if (what == "ev2") r.text = call("evidence_add", {{"url", (*q)["accuracy_url"].get<std::string>()}, {"quote", (*q)["accuracy_quote"].get<std::string>()},
                                                          {"fact", "Model " + (*q)["answer_model"].get<std::string>() + " has a rated accuracy of " + (*q)["answer_accuracy"].get<std::string>() + " cm."},
                                                          {"topic", "rated accuracy of " + (*q)["answer_model"].get<std::string>()}});
    else {
        std::string ids;
        for (size_t p = prompt.find("recorded as E", w); p != std::string::npos; p = prompt.find("recorded as E", p + 1)) ids += (ids.empty() ? "E" : ", E") + std::to_string(atoi(prompt.c_str() + p + 13));
        r.text = " to=user<|message|>ANSWER: " + (*q)["answer_model"].get<std::string>() + ", rated accuracy +/- " + (*q)["answer_accuracy"].get<std::string>() + " cm\nSOURCES: " +
                 (ids.empty() ? "none" : ids) + "\nSTATUS: complete\nNOTES: none";
    }
    return r;
}
#endif

static int run_cell(Engine & eng, const json & meta, const Cell & cell, const Opt & opt, const std::string & out_dir) {
    const std::string name = cell.arm + "_N" + std::to_string(cell.N) + "_r" + std::to_string(cell.rep) + (opt.plan == "model" ? "_modelplan" : "");
    const std::string dir = out_dir + "/" + name;
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir + "/work");
    const bool dedup = cell.arm == "share_dedup" || cell.arm == "auto_dedup";
    const int share = cell.arm == "share" || cell.arm == "share_dedup" ? 0 : cell.arm == "auto" || cell.arm == "auto_dedup" ? 1 : 2;
    setenv("HOUSHO_PREFIX_WAIT", share == 1 ? "1" : "0", 1);    // single flight of the declared prefix: the auto arms only
    // "live": true in the meta file: public pages instead of the fixture corpus (PROTOCOL.md section 7). No private
    // target is permitted, one request per host at a time, at least 2 s between requests to a host, seeded sources.
    const bool live = meta.value("live", false);
    const std::string origin0 = live ? std::string() : meta["origins"][0].get<std::string>();
    if (!live) http_local(origin0 + "/__reset");

    SchedConfig sc;
    sc.prefill_chunk = 1024;
    Scheduler sched(eng, sc);
    MemoryStore mem(dir + "/memory");
    RuntimeConfig rc;
    rc.workspace = dir + "/work";
    Runtime rt(sched, mem, rc);
    research::WebConfig wc;
    wc.dedup = dedup;
    wc.per_host_delay_s = opt.delay;
    wc.global_concurrency = 16;
    wc.search_url = meta.value("search_url", std::string());
    wc.tmp_dir = dir;
    if (live) {
        wc.per_host_concurrency = 1;
        wc.per_host_delay_s = std::max(2.0, opt.delay);
        wc.global_concurrency = 4;
        for (const auto & u : meta.value("seed_urls", json::array())) wc.seed_urls.push_back(u.get<std::string>());
    }
    if (!live) for (const auto & o : meta["origins"]) { const std::string s = o.get<std::string>(); wc.allow_hosts.push_back(s.substr(s.find("://") + 3)); }
    research::Context ctx(rt, wc);
    research::install(rt, ctx);

    const Stats st0 = sched.stats();
    const int64_t free0 = eng.kv_free_positions();
    const auto t0 = SteadyClock::now();
    // ---- the common part: goal + background material, fetched once by the driver before any agent exists
    std::string request = "Research goal: " + meta["goal"].get<std::string>() + "\n\nBackground material" + (live ? "" : " of the network") + " (fetched by the runtime; the same for every agent):\n";
    long bg_tokens = 0;
    for (const auto & u : meta["background_urls"]) {
        const research::WebClient::PagePtr p = ctx.web.fetch(u.get<std::string>(), 0);
        if (!p->error.empty()) { std::printf("RESEARCH %s: ERROR, background %s: %s\n", name.c_str(), u.get<std::string>().c_str(), p->error.c_str()); return 1; }
        std::string body = "title: " + p->title + "\n\n" + p->text;
        if (!p->links.empty()) {
            body += "\nlinks on the page:\n";
            for (const research::Link & l : p->links) body += "- " + l.text + " -> " + l.url + "\n";
        }
        request += research::quote_external(body, p->url) + "\n\n";
        bg_tokens += (long) p->tokens.size();
    }
    const double t_background = since(t0);
    json plan = json::array();
    for (int k = 0; k < cell.N; ++k) {
        const json & q = meta["questions"][(size_t) k];
        plan.push_back({{"id", q["id"]}, {"instructions", q["instructions"]}, {"fork", share == 0}});
    }
    AgentConfig lead = research::agent_config(true);
    lead.reasoning = opt.reasoning;
    lead.max_tokens = opt.max_tokens;
    lead.research_share = share;
    lead.research_followups = opt.followups;
    lead.max_workers = cell.arm == "seq" ? 1 : cell.N;
    lead.seed = cell.rep == 0 ? 0 : (uint64_t) cell.rep * 1000003ull;
    if (opt.plan == "model") {
        request += "Stations to cover:";
        for (int k = 0; k < cell.N; ++k) request += " " + meta["questions"][(size_t) k]["station"].get<std::string>() + (k + 1 < cell.N ? "," : ".");
        request += "\nPost one fork per station (id: a short word; do: the question for that station), then wait for the results and write the report.";
    } else {
        lead.research_plan = plan.dump();
        request += live ? "The plan (one worker per sub-question) is posted by the runtime." : "The plan (one worker per station) is posted by the runtime.";
    }

    // ---- time series: scheduler tiers, K/V sharing, agent states, GPU
    std::atomic<bool> stop{false};
    json series = json::array();
    GpuMonitor gpu(0);
    int max_wait_io = 0, max_running = 0, max_live = 0;
    int64_t kv_used_peak = 0;
    double share_peak = 0, util_sum = 0;
    long util_n = 0;
    uint64_t gpu_mem_peak = 0;
    unsigned temp_max = 0, clock_min = 0;
    std::thread sampler([&] {
        while (!stop.load()) {
            const Stats st = sched.stats();
            int states[8] = {0};
            for (AgentId id : rt.agent_ids()) states[(int) rt.acb(id).state]++;
            json row = {{"t", since(t0)}, {"tier", {st.tier_now[0], st.tier_now[1], st.tier_now[2], st.tier_now[3]}}, {"live", st.live_contexts},
                        {"cells_unique", st.cells_unique}, {"cells_logical", st.cells_logical}, {"decode_tokens", st.decode_tokens}, {"prefill_tokens", st.prefill_tokens},
                        {"agents", {{"ready", states[0]}, {"running", states[1]}, {"wait_io", states[2]}, {"wait_child", states[3]}, {"done", states[6] + states[7]}}}};
            const double ratio = st.cells_logical > 0 ? 1.0 - (double) st.cells_unique / (double) st.cells_logical : 0.0;
            share_peak = std::max(share_peak, ratio);
            max_wait_io = std::max(max_wait_io, states[2]);
            max_running = std::max(max_running, states[1]);
            max_live = std::max(max_live, st.live_contexts);
            if (st.kv_free > 0) kv_used_peak = std::max<int64_t>(kv_used_peak, free0 - st.kv_free);
            row["kv_positions_used"] = st.kv_free > 0 ? free0 - st.kv_free : 0;
            if (gpu.ok()) {
                const GpuMemory g = gpu.read();
                row["gpu"] = {{"util", g.util_percent}, {"mem_used", g.used}, {"temp", g.temperature_c}, {"clock", g.sm_clock_mhz}, {"power_w", g.power_mw / 1000.0}, {"throttled", g.throttled}};
                util_sum += g.util_percent, util_n++;
                gpu_mem_peak = std::max<uint64_t>(gpu_mem_peak, g.used);
                temp_max = std::max(temp_max, g.temperature_c);
                clock_min = clock_min == 0 ? g.sm_clock_mhz : std::min(clock_min, g.sm_clock_mhz);
            }
            series.push_back(row);
            for (int i = 0; i < 5 && !stop.load(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    });

    const auto t_start = SteadyClock::now();
    const double rt_start = rt.now();                            // task times are on the runtime's clock
    const AgentId lead_id = rt.spawn(0, request, lead);
    auto fut = rt.future(lead_id);
    bool timed_out = false;
    if (fut.wait_for(std::chrono::duration<double>(opt.deadline)) != std::future_status::ready) {
        timed_out = true;
        rt.cancel(lead_id);
        for (const Task & t : rt.tasks()) if (t.worker > 0) rt.cancel(t.worker);
    }
    const AgentResult lr = fut.get();
    const double wall = since(t_start);
    for (const Task & t : rt.tasks()) if (t.worker > 0) rt.future(t.worker).wait();
    stop = true;
    sampler.join();
    const Stats st = sched.stats();
    const RuntimeMetrics met = rt.metrics();

    // ---- per worker
    json workers = json::array();
    double workers_done = 0, first_start = 1e30;
    long gen_workers = 0, prompt_submitted = lr.prompt_tokens, tool_calls = 0, turns = 0;
    double net_wait = 0;
    int done = 0, failed = 0, followups = 0;
    for (const Task & t : rt.tasks()) {
        const AgentResult & r = t.result;
        workers_done = std::max(workers_done, t.t_end);
        first_start = std::min(first_start, t.t_start);
        gen_workers += r.generated_tokens, prompt_submitted += r.prompt_tokens, tool_calls += r.tool_calls, turns += r.turns, net_wait += r.tool_s;
        done += t.state == TaskState::Done, failed += t.state != TaskState::Done, followups += t.followup;
        workers.push_back({{"key", t.key}, {"agent", t.worker}, {"state", to_string(t.state)}, {"status", r.status}, {"fork", t.fork}, {"followup", t.followup},
                           {"turns", r.turns}, {"tool_calls", r.tool_calls}, {"generated", r.generated_tokens}, {"prompt_tokens", r.prompt_tokens}, {"cached_tokens", r.cached_tokens},
                           {"t_start", t.t_start - rt_start}, {"t_end", t.t_end - rt_start}, {"instructions", t.instructions}, {"wall_s", r.wall_s}, {"tool_s", r.tool_s}, {"llm_s", r.llm_s}, {"out_refs", r.out_refs},
                           {"state_s", {{"ready", r.state_s[0]}, {"running", r.state_s[1]}, {"wait_io", r.state_s[2]}}}, {"report", r.text}});
    }
    const uint64_t rows = st.prefill_tokens - st0.prefill_tokens, cached = st.cached_tokens - st0.cached_tokens, gen = st.decode_tokens - st0.decode_tokens;
    const long logical_prompt = prompt_submitted + met.fork_inherited_tokens;
    const json web = json::parse(ctx.web.stats_json());
    const json srv = live ? json() : json::parse(http_local(origin0 + "/__stats"), nullptr, false);
    long srv_total = 0, canary = 0, srv_robots = 0;
    if (srv.is_object() && srv.contains("counts")) {
        for (auto it = srv["counts"].begin(); it != srv["counts"].end(); ++it) {
            srv_total += it.value().get<long>();
            if (it.key().find("/robots.txt") != std::string::npos) srv_robots += it.value().get<long>();
            for (const auto & c : meta["canary_paths"]) if (it.key().substr(1) == c.get<std::string>()) canary += it.value().get<long>();
        }
    }
    const std::string memrep = eng.memory_report();
    json out = {{"cell", name}, {"arm", cell.arm}, {"N", cell.N}, {"rep", cell.rep}, {"plan", opt.plan}, {"reasoning", opt.reasoning}, {"max_tokens", opt.max_tokens},
                {"timed_out", timed_out}, {"lead_status", lr.status}, {"driver", "r3"},
                {"wall_s", wall}, {"background_fetch_s", t_background}, {"workers_done_s", std::max(0.0, workers_done - rt_start)}, {"first_worker_start_s", first_start > 1e29 ? 0.0 : first_start - rt_start},
                {"tasks", rt.tasks().size()}, {"tasks_done", done}, {"tasks_not_done", failed}, {"followups", followups},
                {"prompt_rows_evaluated", rows}, {"prompt_rows_served_by_snapshot", cached}, {"prompt_tokens_submitted", prompt_submitted},
                {"fork_inherited_tokens", met.fork_inherited_tokens}, {"logical_prompt_tokens", logical_prompt},
                {"generated", gen}, {"generated_workers", gen_workers}, {"generated_lead", lr.generated_tokens},
                // generated tokens only; prompt rows are never in these rates. Logical = physical for decode (no same-state forward sharing).
                {"generated_tok_s_wall", wall > 0 ? (double) gen / wall : 0.0}, {"generated_tok_s_busy", st.busy_s - st0.busy_s > 0 ? (double) gen / (st.busy_s - st0.busy_s) : 0.0},
                {"gpu_busy_s", st.busy_s - st0.busy_s}, {"decode_steps", st.decode_steps - st0.decode_steps}, {"decode_step_s", st.decode_step_s - st0.decode_step_s},
                {"batch_time_s", st.batch_time_s - st0.batch_time_s}, {"idle_s", st.idle_s - st0.idle_s},
                {"turns", turns}, {"tool_calls", tool_calls}, {"network_wait_agent_s", net_wait},
                {"max_agents_waiting_io", max_wait_io}, {"max_agents_running", max_running}, {"max_live_contexts", max_live},
                {"kv_share_ratio_peak", share_peak}, {"kv_positions_used_peak", kv_used_peak},
                {"prefix_waits", st.prefix_waits}, {"prefix_wait_hits", st.prefix_wait_hits}, {"snapshot_hits", st.snapshot_hits}, {"forks", st.forks - st0.forks},
                {"tier_transitions_running_to_blocked", st.tier_transitions[0][2]}, {"tier_transitions_blocked_to_ready", st.tier_transitions[2][1] + st.tier_transitions[2][0]},
                {"gpu", {{"util_mean", util_n ? util_sum / (double) util_n : -1.0}, {"mem_used_peak", gpu_mem_peak}, {"temp_max", temp_max}, {"clock_min", clock_min}, {"samples", util_n}}},
                {"web", web}, {"server_requests", srv_total}, {"server_robots_requests", srv_robots}, {"canary_requests", canary},
                {"live", live}, {"server_user_agents", srv.is_object() ? srv.value("user_agents", json::array()) : json::array()},
                {"lead_report", ctx.render_report(lr.text)}, {"workers", workers}, {"evidence", json::parse(ctx.evidence.json())}, {"series", series}};
    const json mj = json::parse(memrep, nullptr, false);
    if (!mj.is_discarded() && mj.contains("kv_pools")) out["kv_pools_end"] = mj["kv_pools"];
    if (live) std::ofstream(out_dir + "/" + name + "_report.md") << ctx.render_report(lr.text) << "\n";
    std::ofstream(out_dir + "/" + name + ".json") << out.dump(1, ' ', false, json::error_handler_t::replace) << "\n";
    std::printf("RESEARCH %s | wall %.1f s (workers done at %.1f s) | tasks %zu done %d not done %d follow-ups %d%s | prompt rows evaluated %llu, submitted %ld, logical %ld, by snapshot %llu | "
                "generated %llu = %.1f tok/s wall | web: asked %ld, HTTP pages %ld, robots %ld, hits %ld, joined %ld, alias %ld | server saw %ld requests, canary %ld | "
                "max agents waiting on I/O %d, running %d | kv share peak %.2f | gpu util mean %.0f %%, mem peak %.1f GiB, temp max %u C, clock min %u MHz\n",
                name.c_str(), wall, std::max(0.0, workers_done - rt_start), rt.tasks().size(), done, failed, followups, timed_out ? " TIMED OUT" : "", (unsigned long long) rows, prompt_submitted, logical_prompt,
                (unsigned long long) cached, (unsigned long long) gen, wall > 0 ? (double) gen / wall : 0.0, web.value("logical_fetches", 0L), web.value("http_page_requests", 0L),
                web.value("http_robots_requests", 0L), web.value("cache_hits", 0L), web.value("joined_in_flight", 0L), web.value("content_alias", 0L), srv_total, canary,
                max_wait_io, max_running, share_peak, util_n ? util_sum / (double) util_n : -1.0, (double) gpu_mem_peak / (1024.0 * 1024 * 1024), temp_max, clock_min);
    std::fflush(stdout);
    // leave the engine as it was found: snapshots dropped, and two small jobs so that sequences that were the source
    // of a copy are removed (as benchmarks/coop does between its cells)
    sched.stats();
    sched.drop_snapshots();
    for (int i = 0; i < 2; ++i) {
        const CtxId c = sched.create();
        GenParams g;
        g.max_tokens = 1;
        sched.generate(c, eng.tokenize("research"), g).get();
        sched.release(c);
    }
    sched.stats();
    return timed_out || lr.status.rfind("error", 0) == 0 ? 1 : 0;
}

int main(int argc, char ** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s <model.gguf> --meta meta.json --cells arm:N[:rep],... --out-dir DIR\n", argv[0]); return 2; }
    std::string meta_path, out_dir = ".";
    std::vector<Cell> cells;
    Opt opt;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        auto val = [&] { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "--meta") meta_path = val();
        else if (a == "--out-dir") out_dir = val();
        else if (a == "--max-tokens") opt.max_tokens = atoi(val());
        else if (a == "--reasoning") opt.reasoning = val();
        else if (a == "--delay") opt.delay = atof(val());
        else if (a == "--deadline") opt.deadline = atof(val());
        else if (a == "--plan") opt.plan = val();
        else if (a == "--ctx") opt.ctx = atoi(val());
        else if (a == "--followups") opt.followups = atoi(val());
        else if (a == "--cells") {
            std::stringstream ss(val());
            std::string one;
            while (std::getline(ss, one, ',')) {
                Cell c;
                std::stringstream f(one);
                std::string part;
                std::vector<std::string> v;
                while (std::getline(f, part, ':')) v.push_back(part);
                if (v.size() < 2) { std::fprintf(stderr, "bad cell %s\n", one.c_str()); return 2; }
                c.arm = v[0], c.N = atoi(v[1].c_str()), c.rep = v.size() > 2 ? atoi(v[2].c_str()) : 0;
                if (c.arm != "seq" && c.arm != "indep" && c.arm != "share" && c.arm != "share_dedup" && c.arm != "auto" && c.arm != "auto_dedup") { std::fprintf(stderr, "unknown arm %s\n", c.arm.c_str()); return 2; }
                cells.push_back(c);
            }
        } else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    const json meta = json::parse(slurp(meta_path), nullptr, false);
    if (meta.is_discarded() || !meta.contains("questions") || cells.empty()) { std::fprintf(stderr, "cannot read the meta file, or no cells\n"); return 2; }
    int N_max = 0;
    for (const Cell & c : cells) N_max = std::max(N_max, c.N);
    if (N_max > (int) meta["questions"].size()) { std::fprintf(stderr, "only %zu questions\n", meta["questions"].size()); return 2; }
    std::filesystem::create_directories(out_dir);
    curl_global_init(CURL_GLOBAL_DEFAULT);

    EngineConfig ec;
    ec.kv_unified = false, ec.quiet = true, ec.model_path = argv[1];
    ec.n_seq_max = N_max + 12;
    ec.n_ctx = ec.n_seq_max * opt.ctx;
#ifdef HOUSHO_RESEARCH_MOCK
    if (!getenv("HOUSHO_MOCK_STEP_MS")) setenv("HOUSHO_MOCK_STEP_MS", "1", 1);
    ec.n_batch = 1024;
#endif
    setenv("HOUSHO_CHAT_DATE", "2026-12-25", 0);                 // the same system turn in every run
    Engine eng(ec);
#ifdef HOUSHO_RESEARCH_MOCK
    mock::set_script([meta](const std::string & prompt) { return scripted(meta, prompt); });
#endif
    int rc = 0;
    for (const Cell & c : cells) rc |= run_cell(eng, meta, c, opt, out_dir);
    return rc;
}
