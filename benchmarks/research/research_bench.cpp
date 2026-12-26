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
// Hierarchical cells (PROTOCOL.md addendum 1): arm:N:rep:A with A > 0 areas. An area is a district of the corpus (8
// stations); its common documents are the district's operating notes and the catalogue entries of its models. The N
// questions are the first N/A stations of the first A districts, in every arm.
//   share_dedup    as above: no area documents at all (the existing flat arm on the same questions)
//   flat_area      flat: every worker is a fork of the lead and evaluates its area's documents itself
//   hier           goal -> area node (a fork of the lead that evaluates the area's documents once) -> workers (forks of the node)
//   uncached_area  every worker evaluates everything itself (independent start; the reference of the identity check)
//   auto_area      automatic hierarchy: no fork at all. Every worker is an independent context whose prompt is laid out
//                  system | request | area message || brief with ONE declared boundary (||), and the scheduler runs
//                  with HOUSHO_PREFIX_AUTO_LCP=1: it finds the beginning the areas' prefixes have in common by itself
//   auto_area_plain  the same layout and boundary with HOUSHO_PREFIX_AUTO_LCP=0 (what the automatic discovery adds)
// flat_area, hier, auto_area and uncached_area give every worker the same token sequence; all use the session web cache.
//   --greedy       temperature 0 (identity checks only); --stable: fetched pages are shown without fetch time and cache state
// Dynamic knowledge branching (PROTOCOL.md addendum 2), cells arm:N:rep:A as above:
//   dyn            the plan has A scouts (one per district). A scout fetches its district's documents DURING its run and
//                  then starts the N/A specialists of the district from its own state (tool `branch`: forks of the scout)
//   dyn_private    flat: N specialists forked from the lead; each is told to fetch the same documents itself first
//   --end-group K  dyn only: when every specialist of scout K runs, the group is ended (Runtime::end_group)
//   --dyncheck     no research session: groups forked from workers' states after material obtained mid-run (pool pages, identity)
//   --lifecheck    no research session: the life cycle of a three-level fork on the bare scheduler (pages, identity)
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
#include <future>
#include <map>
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

struct Cell { std::string arm; int N = 0, rep = 0, A = 0; };
struct Opt { int max_tokens = 1200, ctx = 16384; std::string reasoning = "low", plan = "given", end_group; double delay = 0.2, deadline = 900; int followups = 1; bool greedy = false, stable = false; };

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
            const bool hier = prompt.find("Open one area per district") != std::string::npos;     // the hierarchical request: areas first, forks into them
            std::map<std::string, std::string> area_of;
            if (hier) {
                for (const auto & a : meta["areas"]) {
                    bool used = false;
                    for (const auto & qid : a["questions"])
                        for (const auto & q : meta["questions"])
                            if (q["id"] == qid && prompt.find(" " + q["station"].get<std::string>(), pl) != std::string::npos) used = true, area_of[qid.get<std::string>()] = a["id"].get<std::string>();
                    if (!used) continue;
                    std::string urls;
                    for (size_t i = 0; i < a["urls"].size() && i < 4; ++i) urls += (i ? " " : "") + a["urls"][i].get<std::string>();
                    calls += (calls.empty() ? "" : "<|eom|><|start|>assistant") + call("area", {{"id", a["id"].get<std::string>()}, {"title", a["title"].get<std::string>()}, {"url", urls}});
                }
            }
            for (const auto & q : meta["questions"]) {
                const std::string st = q["station"].get<std::string>();
                if (prompt.find(" " + st, pl) == std::string::npos) continue;
                if (hier) calls += (calls.empty() ? "" : "<|eom|><|start|>assistant") + call("fork", {{"id", q["id"].get<std::string>()}, {"do", q["instructions"].get<std::string>()}, {"area", area_of[q["id"].get<std::string>()]}});
                else calls += (calls.empty() ? "" : "<|eom|><|start|>assistant") + call("fork", {{"id", q["id"].get<std::string>()}, {"do", q["instructions"].get<std::string>()}});
            }
            r.text = calls;
            return r;
        }
        r.text = call("yield", {});
        return r;
    }
    const size_t k0 = w + tag.size(), k1 = prompt.find('`', k0);
    std::string key = prompt.substr(k0, k1 - k0);
    if (key.rfind("scout-", 0) == 0) {
        // a scout of the dynamic cells: reads its district's documents, then starts the specialists from its own state
        const json * ar = nullptr;
        for (const auto & a : meta["areas"]) if ("scout-" + a["id"].get<std::string>() == key) ar = &a;
        if (!ar) { r.text = " to=user<|message|>ANSWER: unknown\nSOURCES: none\nSTATUS: failed\nNOTES: unknown district"; return r; }
        const int step = count_from("<|start|>assistant", w);
        auto urls = [&](size_t from, size_t to) { std::string u; for (size_t i = from; i < to && i < (*ar)["urls"].size(); ++i) u += (u.empty() ? "" : " ") + (*ar)["urls"][i].get<std::string>(); return u; };
        if (step <= 1) r.text = call("web_fetch", {{"url", urls(0, 4)}});
        else if (step == 2 && (*ar)["urls"].size() > 4) r.text = call("web_fetch", {{"url", urls(4, 8)}});
        else if (step <= 3 && prompt.find("ok: specialist ", w) == std::string::npos) {
            std::string calls;
            for (const auto & qid : (*ar)["questions"])
                for (const auto & q : meta["questions"])
                    if (q["id"] == qid && prompt.find("- " + qid.get<std::string>() + ":", w) != std::string::npos)
                        calls += (calls.empty() ? "" : "<|eom|><|start|>assistant") + call("branch", {{"id", qid.get<std::string>()}, {"do", q["instructions"].get<std::string>()}});
            r.text = calls;
        } else r.text = " to=user<|message|>ANSWER: delegated to the specialists of the district\nSOURCES: none\nSTATUS: complete\nNOTES: specialists started from the state that has read the district's documents";
        return r;
    }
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
    std::vector<std::string> seq = {"claim"};
    const bool pre = prompt.find("Before you start, fetch", w) != std::string::npos;          // dyn_private: the district's documents, read privately
    const json * my_area = nullptr;
    if (meta.contains("areas")) for (const auto & a : meta["areas"]) for (const auto & qid : a["questions"]) if (qid == key) my_area = &a;
    if (pre && my_area) { seq.push_back("pre1"); if ((*my_area)["urls"].size() > 4) seq.push_back("pre2"); }
    seq.insert(seq.end(), {"station", "sensor"});
    if (pdf) seq.push_back("pdf");
    seq.insert(seq.end(), {"ev1", "ev2", "final"});
    const std::string what = seq[(size_t) std::min<int>(std::max(1, step), (int) seq.size()) - 1];
    if (what == "claim") r.text = call("topic_claim", {{"topic", "primary gauge of station " + (*q)["station"].get<std::string>()}});
    else if (what == "pre1" || what == "pre2") {
        std::string u;
        for (size_t i = what == "pre1" ? 0 : 4; i < (what == "pre1" ? 4u : 8u) && i < (*my_area)["urls"].size(); ++i) u += (u.empty() ? "" : " ") + (*my_area)["urls"][i].get<std::string>();
        r.text = call("web_fetch", {{"url", u}});
    }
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

// Life cycle of a three-level fork on the bare scheduler (no agent, no web): root -> one node per area -> leaves.
//   - a fork takes no K/V positions; an area node's positions are evaluated once
//   - the root and every node are RELEASED before any leaf generates: the leaves must survive (their pages are theirs
//     by reference) and their greedy replies must equal those of contexts that evaluated everything themselves
//   - when the leaves of one area are released its node's positions return to the pool, the other area is untouched
//     and still continues identically; when every leaf is released nothing of the tree is left
// Run it with HOUSHO_MUSE_KV_CHECK=1 (every page-table entry a step reads must be a held page) and HOUSHO_KV_POISON=1
// (a freed page is overwritten), so that a leaf reading a page it does not hold cannot pass unnoticed.
static int run_lifecheck(Engine & eng, const json & meta, const std::string & out_dir) {
    SchedConfig sc;
    sc.prefill_chunk = 1024;
    Scheduler sched(eng, sc);
    const int A = 2, L = 4, G = 48;
    auto text = [&](const char * key, int from, int n) {
        std::string s;
        for (int k = 0; k < n; ++k) {
            const json & q = meta["questions"][(size_t) ((from + k) % (int) meta["questions"].size())];
            s += std::string(key) + " " + q["station"].get<std::string>() + ": " + q["instructions"].get<std::string>() + " " + q["station_quote"].get<std::string>() + ". " + q["accuracy_quote"].get<std::string>() + ".\n";
        }
        return s;
    };
    const std::vector<Token> root_t = eng.tokenize("Research goal: " + meta["goal"].get<std::string>() + "\n" + text("registry", 0, 24));
    std::vector<std::vector<Token>> area_t, leaf_t, leaf2_t;
    for (int a = 0; a < A; ++a) area_t.push_back(eng.tokenize("\nDocuments of area " + std::to_string(a) + ":\n" + text("notes", 24 + 16 * a, 16)));
    for (int i = 0; i < A * L; ++i) {
        leaf_t.push_back(eng.tokenize("\nQuestion " + std::to_string(i) + ": " + meta["questions"][(size_t) i]["question"].get<std::string>() + "\nAnswer:"));
        leaf2_t.push_back(eng.tokenize("\nSecond question " + std::to_string(i) + ": in which year was the station commissioned?\nAnswer:"));
    }
    int fails = 0;
    json steps = json::array();
    {
        // the hierarchy evaluates two messages in two jobs where the flat arrangement evaluates their concatenation in
        // one: the token sequences must be the same (a message begins and ends with control tokens, so they are)
        const ChatFormat & fmt = eng.chat();
        const std::string m1 = fmt.user_message("[Runtime: documents common to research area `d0`.]\n" + text("notes", 3, 4)), m2 = fmt.user_message("[You are now research worker `q00`.]");
        std::vector<Token> sep = eng.tokenize(m1);
        const std::vector<Token> t2 = eng.tokenize(m2 + fmt.generation_prompt("low")), joined = eng.tokenize(m1 + m2 + fmt.generation_prompt("low"));
        sep.insert(sep.end(), t2.begin(), t2.end());
        const bool ok = sep == joined;
        std::printf("LIFECHECK [%s] an area message and a brief tokenized separately are the tokens of their concatenation (%zu tokens)\n", ok ? "PASS" : "FAIL", joined.size());
        steps.push_back({{"ok", ok}, {"what", "message tokens concatenate"}});
        fails += !ok;
    }
    // Positions in use, read when the scheduler is idle. A release (and the removal of a sequence that was the source
    // of a copy) takes effect with the next pass, so two one-token jobs are run first, as between the benchmark's cells;
    // the readings are therefore compared with a tolerance of two pages.
    auto used = [&](int64_t free0) {
        for (int i = 0; i < 2; ++i) {
            const CtxId c = sched.create();
            GenParams g;
            g.max_tokens = 1;
            sched.generate(c, eng.tokenize("research"), g).get();
            sched.release(c);
        }
        sched.stats();                                           // synchronises with the scheduler's thread
        const int64_t fr = eng.kv_free_positions();
        return fr > 0 ? free0 - fr : (int64_t) -1;
    };
    auto near = [](int64_t a, int64_t b) { return a - b <= 128 && b - a <= 128; };
    auto check = [&](bool ok, const std::string & what) {
        std::printf("LIFECHECK [%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
        std::fflush(stdout);
        steps.push_back({{"ok", ok}, {"what", what}});
        fails += !ok;
    };
    auto greedy = [&](int n) { GenParams g; g.max_tokens = n; g.temperature = 0.0f; return g; };
    sched.stats();
    const int64_t free0 = eng.kv_free_positions();
    bool kv = free0 > 0;
    const int page = 64;                                         // K/V page length of the native engine: a partly filled page is copied on the first write
    // 1. root
    const CtxId root = sched.create();
    sched.generate(root, root_t, greedy(0)).get();
    const int64_t u_root = used(free0);
    if (u_root <= 0) kv = false;                                 // an engine without K/V accounting (the scripted one): the position checks are skipped
    check(!kv || (u_root >= (int64_t) root_t.size() - page && u_root <= (int64_t) root_t.size() + 3 * page), "root evaluated once: " + std::to_string(root_t.size()) + " tokens, " + std::to_string(u_root) + " positions in use");
    // 2. area nodes: forks of the root that evaluate the area's documents (one scheduler pass for all)
    std::vector<CtxId> node;
    std::vector<std::shared_future<GenResult>> f;
    for (int a = 0; a < A; ++a) node.push_back(sched.create(root));
    const int64_t u_fork = used(free0);
    check(!kv || near(u_fork, u_root), "forking the root for " + std::to_string(A) + " area nodes takes no positions (" + std::to_string(u_fork) + ")");
    long area_sum = 0;
    for (int a = 0; a < A; ++a) f.push_back(sched.generate(node[(size_t) a], area_t[(size_t) a], greedy(0))), area_sum += (long) area_t[(size_t) a].size();
    for (auto & x : f) x.get();
    f.clear();
    const int64_t u_nodes = used(free0);
    check(!kv || (u_nodes - u_root >= area_sum - 2 * page && u_nodes - u_root <= area_sum + (int64_t) A * 2 * page + 2 * page), "area nodes evaluated once each: " + std::to_string(area_sum) + " tokens, " + std::to_string(u_nodes - u_root) + " positions more");
    // 3. leaves: forks of the nodes; then the root and every node end before any leaf has run
    std::vector<CtxId> leaf;
    for (int i = 0; i < A * L; ++i) leaf.push_back(sched.create(node[(size_t) (i / L)]));
    const int64_t u_leaves = used(free0);
    check(!kv || near(u_leaves, u_nodes), "forking " + std::to_string(A * L) + " leaves takes no positions (" + std::to_string(u_leaves) + ")");
    sched.release(root);
    for (CtxId n : node) sched.release(n);
    const int64_t u_rel = used(free0);
    check(!kv || near(u_rel, u_nodes), "root and area nodes released while their leaves live: no position is freed (" + std::to_string(u_rel) + ")");
    std::vector<std::vector<Token>> rep1((size_t) (A * L)), rep2((size_t) (A * L)), ref1((size_t) (A * L)), ref2((size_t) (A * L));
    for (int i = 0; i < A * L; ++i) f.push_back(sched.generate(leaf[(size_t) i], leaf_t[(size_t) i], greedy(G)));
    bool err = false;
    for (int i = 0; i < A * L; ++i) { const GenResult r = f[(size_t) i].get(); err |= r.reason == StopReason::Error; rep1[(size_t) i] = r.tokens; }
    f.clear();
    check(!err, "every leaf generated after its parent and grandparent had ended");
    const int64_t u_run = used(free0);
    // 4. the leaves of area 0 end: its node's positions return, area 1 is untouched and continues
    for (int i = 0; i < L; ++i) sched.release(leaf[(size_t) i]);
    const int64_t u_a0 = used(free0);
    check(!kv || (u_run - u_a0 >= (int64_t) area_t[0].size() - 2 * page && u_a0 >= u_root + (int64_t) area_t[1].size() - 2 * page),
          "leaves of area 0 released: " + std::to_string(u_run - u_a0) + " positions freed (its node held " + std::to_string(area_t[0].size()) + "), root and area 1 still held (" + std::to_string(u_a0) + " in use)");
    for (int i = L; i < A * L; ++i) f.push_back(sched.generate(leaf[(size_t) i], leaf2_t[(size_t) i], greedy(G)));
    for (int i = L; i < A * L; ++i) { const GenResult r = f[(size_t) (i - L)].get(); err |= r.reason == StopReason::Error; rep2[(size_t) i] = r.tokens; }
    f.clear();
    check(!err, "the leaves of area 1 continued after area 0 had been freed");
    for (int i = L; i < A * L; ++i) sched.release(leaf[(size_t) i]);
    const int64_t u_end = used(free0);
    check(!kv || near(u_end, 0), "every leaf released: nothing of the tree is held (" + std::to_string(u_end) + " positions in use)");
    // 5. reference: contexts that evaluate everything themselves, in sharing scopes of their own
    std::vector<CtxId> ref;
    for (int i = 0; i < A * L; ++i) {
        const CtxId c = sched.create();
        sched.set_scope(c, 0x11fe000000ull + (uint64_t) i);
        std::vector<Token> all = root_t;
        all.insert(all.end(), area_t[(size_t) (i / L)].begin(), area_t[(size_t) (i / L)].end());
        all.insert(all.end(), leaf_t[(size_t) i].begin(), leaf_t[(size_t) i].end());
        f.push_back(sched.generate(c, all, greedy(G)));
        ref.push_back(c);
    }
    for (int i = 0; i < A * L; ++i) ref1[(size_t) i] = f[(size_t) i].get().tokens;
    f.clear();
    for (int i = L; i < A * L; ++i) f.push_back(sched.generate(ref[(size_t) i], leaf2_t[(size_t) i], greedy(G)));
    for (int i = L; i < A * L; ++i) ref2[(size_t) i] = f[(size_t) (i - L)].get().tokens;
    f.clear();
    for (CtxId c : ref) sched.release(c);
    int same1 = 0, same2 = 0;
    long ntok = 0;
    for (int i = 0; i < A * L; ++i) same1 += rep1[(size_t) i] == ref1[(size_t) i] && !rep1[(size_t) i].empty(), ntok += (long) rep1[(size_t) i].size();
    for (int i = L; i < A * L; ++i) same2 += rep2[(size_t) i] == ref2[(size_t) i] && !rep2[(size_t) i].empty(), ntok += (long) rep2[(size_t) i].size();
    check(same1 == A * L, "greedy replies of the leaves equal the uncached evaluation: " + std::to_string(same1) + " of " + std::to_string(A * L));
    check(same2 == A * L - L, "greedy continuations of area 1 after area 0 was freed equal the uncached evaluation: " + std::to_string(same2) + " of " + std::to_string(A * L - L));
    std::printf("LIFECHECK %s: %d checks failed; %ld generated tokens compared; root %zu, areas %zu + %zu tokens; K/V accounting %s\n", fails ? "FAILED" : "ALL PASSED", fails, ntok,
                root_t.size(), area_t[0].size(), area_t[1].size(), kv ? "checked" : "not available on this engine (skipped)");
    std::fflush(stdout);
    std::ofstream(out_dir + "/lifecheck.json") << json({{"failed", fails}, {"steps", steps}, {"generated_compared", ntok}, {"kv_checked", kv}}).dump(1) << "\n";
    sched.drop_snapshots();
    return fails ? 1 : 0;
}

// Dynamic knowledge branching on the bare scheduler (PROTOCOL.md addendum 2): groups that begin from material obtained
// during execution, with the existing create(parent) / generate / release only. Pages are counted by the K/V pools
// themselves (pages referenced, global and local pool apart), not from Stats::kv_free.
static int run_dyncheck(Engine & eng, const json & meta, const std::string & out_dir) {
    SchedConfig sc;
    sc.prefill_chunk = 1024;
    Scheduler sched(eng, sc);
    const int G = 48;
    auto text = [&](const char * key, int from, int n) {
        std::string s;
        for (int k = 0; k < n; ++k) {
            const json & q = meta["questions"][(size_t) ((from + k) % (int) meta["questions"].size())];
            s += std::string(key) + " " + q["station"].get<std::string>() + ": " + q["instructions"].get<std::string>() + " " + q["station_quote"].get<std::string>() + ". " + q["accuracy_quote"].get<std::string>() + ".\n";
        }
        return s;
    };
    typedef std::vector<Token> Toks;
    auto cat = [](std::initializer_list<const Toks *> parts) { Toks a; for (const Toks * x : parts) a.insert(a.end(), x->begin(), x->end()); return a; };
    const Toks root_t = eng.tokenize("Research goal: " + meta["goal"].get<std::string>() + "\n" + text("registry", 0, 24));
    const Toks wq[2] = {eng.tokenize("\nWorker 0, first question: which districts are named above?\nAnswer:"), eng.tokenize("\nWorker 1, first question: which sensor models are named above?\nAnswer:")};
    const Toks mat[2] = {eng.tokenize("\n[tool result] Document found during the run, district notes A:\n" + text("notes", 24, 20)), eng.tokenize("\n[tool result] Document found during the run, district notes B:\n" + text("notes", 44, 20))};
    const Toks mat2 = eng.tokenize("\n[tool result] A further document found by a specialist:\n" + text("annex", 64, 12));
    const int n_g[2] = {4, 3};
    std::vector<Toks> sq, sq2;
    for (int i = 0; i < 9; ++i) {
        sq.push_back(eng.tokenize("\nSpecialist question " + std::to_string(i) + ": " + meta["questions"][(size_t) i]["question"].get<std::string>() + "\nAnswer:"));
        sq2.push_back(eng.tokenize("\nSecond question " + std::to_string(i) + ": in which year was the station commissioned?\nAnswer:"));
    }
    int fails = 0;
    json steps = json::array();
    auto check = [&](bool ok, const std::string & what) {
        std::printf("DYNCHECK [%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
        std::fflush(stdout);
        steps.push_back({{"ok", ok}, {"what", what}});
        fails += !ok;
    };
    struct Pool { long g = -1, l = -1; double g_gib = 0, l_gib = 0; };
    bool have = true;
    auto pool = [&]() {
        for (int i = 0; i < 2; ++i) {                            // a release takes effect with the next pass
            const CtxId c = sched.create();
            GenParams g;
            g.max_tokens = 1;
            sched.generate(c, eng.tokenize("research"), g).get();
            sched.release(c);
        }
        for (int i = 0; i < 2; ++i) sched.stats();
        Pool p;
        const json mj = json::parse(eng.memory_report(), nullptr, false);
        if (mj.is_discarded() || !mj.contains("kv_pools")) { have = false; return p; }
        const json & k = mj["kv_pools"];
        if (k.contains("global")) p.g = k["global"].value("pages_referenced", 0L), p.g_gib = (double) k["global"].value("gpu_bytes_in_use", (uint64_t) 0) / (1024.0 * 1024 * 1024);
        p.l = k.contains("local") ? k["local"].value("pages_referenced", 0L) : 0;
        if (k.contains("local")) p.l_gib = (double) k["local"].value("gpu_bytes_in_use", (uint64_t) 0) / (1024.0 * 1024 * 1024);
        return p;
    };
    auto show = [](const Pool & p) { char b[160]; snprintf(b, sizeof b, "global %ld pages (%.3f GiB), local %ld pages (%.3f GiB)", p.g, p.g_gib, p.l, p.l_gib); return std::string(b); };
    auto greedy = [&](int n) { GenParams g; g.max_tokens = n; g.temperature = 0.0f; return g; };
    const long tol = 4;                                          // pages: the two one-token contexts and partly filled pages
    const Pool p0 = pool();
    // 1. root; two workers forked from it answer a first question
    const CtxId root = sched.create();
    sched.generate(root, root_t, greedy(0)).get();
    CtxId w[2];
    Toks wrep[2];
    bool err = false;
    {
        std::shared_future<GenResult> f[2];
        for (int k = 0; k < 2; ++k) w[k] = sched.create(root), f[k] = sched.generate(w[k], wq[k], greedy(G));
        for (int k = 0; k < 2; ++k) { const GenResult r = f[k].get(); err |= r.reason == StopReason::Error; wrep[k] = r.tokens; }
    }
    check(!err, "root evaluated; 2 workers forked from it completed a first turn");
    // 2. each worker obtains a document DURING its run (evaluated once, in the worker); a group of specialists is forked from that state
    {
        std::shared_future<GenResult> f[2];
        for (int k = 0; k < 2; ++k) f[k] = sched.generate(w[k], mat[k], greedy(0));
        for (int k = 0; k < 2; ++k) f[k].get();
    }
    Toks hist[2];
    for (int k = 0; k < 2; ++k) hist[k] = cat({&root_t, &wq[k], &wrep[k], &mat[k]});
    check(sched.length(w[0]) == (int) hist[0].size() && sched.length(w[1]) == (int) hist[1].size(),
          "a worker's context is root + question + its reply + the document: " + std::to_string(sched.length(w[0])) + " and " + std::to_string(sched.length(w[1])) + " tokens");
    const Pool p_w = pool();
    std::vector<CtxId> sp;                                       // 0..3: group of worker 0; 4..6: group of worker 1
    std::vector<int> of;
    for (int k = 0; k < 2; ++k) for (int j = 0; j < n_g[k]; ++j) sp.push_back(sched.create(w[k])), of.push_back(k);
    const Pool p_fork = pool();
    check(!have || (std::labs(p_fork.g - p_w.g) <= tol && std::labs(p_fork.l - p_w.l) <= tol), "forking 7 specialists from the two workers' states references no new page: " + show(p_w) + " -> " + show(p_fork));
    // 3. the parents end (root and both workers) before any specialist has run
    sched.release(root);
    for (int k = 0; k < 2; ++k) sched.release(w[k]);
    const Pool p_rel = pool();
    check(!have || (std::labs(p_rel.g - p_w.g) <= tol && p_rel.l <= p_w.l + tol), "root and both workers released while their specialists live: the pages stay referenced: " + show(p_rel));
    std::vector<Toks> rep1(sp.size()), rep2(sp.size());
    {
        std::vector<std::shared_future<GenResult>> f;
        for (size_t i = 0; i < sp.size(); ++i) f.push_back(sched.generate(sp[i], sq[i], greedy(G)));
        for (size_t i = 0; i < sp.size(); ++i) { const GenResult r = f[i].get(); err |= r.reason == StopReason::Error; rep1[i] = r.tokens; }
    }
    check(!err, "every specialist generated after its worker and the root had ended");
    const Pool p_run = pool();
    // 4. a second-level group from material a specialist of group 1 obtains after its turn
    const size_t s1 = 4;
    sched.generate(sp[s1], mat2, greedy(0)).get();
    CtxId sub[2];
    for (int j = 0; j < 2; ++j) sub[j] = sched.create(sp[s1]);
    const Pool p_sub = pool();
    // 5. group 0 is no longer needed: its 4 specialists are released
    for (int j = 0; j < n_g[0]; ++j) sched.release(sp[(size_t) j]);
    const Pool p_g0 = pool();
    const long own0 = (long) (wq[0].size() + wrep[0].size() + mat[0].size()) / 64;      // whole pages only group 0 held
    check(!have || (p_sub.g - p_g0.g >= own0 - 2 && p_g0.l <= p_sub.l), "group 0 ended: " + std::to_string(p_sub.g - p_g0.g) + " global and " + std::to_string(p_sub.l - p_g0.l) +
          " local pages are no longer referenced (its worker's own history was " + std::to_string(own0) + " whole pages); still referenced: " + show(p_g0));
    // 6. group 1 goes on; then it ends too, and the second-level group runs after its parent chain is gone
    {
        std::vector<std::shared_future<GenResult>> f;
        for (size_t i = s1 + 1; i < sp.size(); ++i) f.push_back(sched.generate(sp[i], sq2[i], greedy(G)));
        for (size_t i = s1 + 1; i < sp.size(); ++i) { const GenResult r = f[i - s1 - 1].get(); err |= r.reason == StopReason::Error; rep2[i] = r.tokens; }
    }
    check(!err, "the other group continued after group 0 had been freed");
    for (size_t i = s1; i < sp.size(); ++i) sched.release(sp[i]);
    const Pool p_g1 = pool();
    Toks subrep[2];
    {
        std::shared_future<GenResult> f[2];
        for (int j = 0; j < 2; ++j) f[j] = sched.generate(sub[j], sq[(size_t) (7 + j)], greedy(G));
        for (int j = 0; j < 2; ++j) { const GenResult r = f[j].get(); err |= r.reason == StopReason::Error; subrep[j] = r.tokens; }
    }
    check(!err, "the second-level group generated after its parent specialist, that specialist's group, the worker and the root had all ended");
    check(!have || p_g1.g < p_g0.g, "group 1 ended except what the second-level group needs: " + show(p_g1));
    for (int j = 0; j < 2; ++j) sched.release(sub[j]);
    const Pool p_end = pool();
    check(!have || (p_end.g <= p0.g + tol && p_end.l <= p0.l + tol), "everything released: " + show(p_end) + " (before the scenario: " + show(p0) + ")");
    // 7. reference: every reply again from a context that evaluates its whole token sequence itself, in a sharing scope of its own
    int same = 0, compared = 0;
    long ntok = 0;
    auto ref = [&](const Toks & all, const Toks & got, uint64_t scope, const Toks * more = nullptr, const Toks * got2 = nullptr) {
        const CtxId c = sched.create();
        sched.set_scope(c, 0x22fe000000ull + scope);
        const GenResult r = sched.generate(c, all, greedy(G)).get();
        compared++, same += r.tokens == got && !got.empty(), ntok += (long) got.size();
        if (more) {
            const GenResult r2 = sched.generate(c, *more, greedy(G)).get();
            compared++, same += r2.tokens == *got2 && !got2->empty(), ntok += (long) got2->size();
        }
        sched.release(c);
    };
    for (int k = 0; k < 2; ++k) ref(cat({&root_t, &wq[k]}), wrep[k], (uint64_t) k);
    for (size_t i = 0; i < sp.size(); ++i) ref(cat({&hist[of[i]], &sq[i]}), rep1[i], 10 + i, i > s1 ? &sq2[i] : nullptr, i > s1 ? &rep2[i] : nullptr);
    for (int j = 0; j < 2; ++j) ref(cat({&hist[1], &sq[s1], &rep1[s1], &mat2, &sq[(size_t) (7 + j)]}), subrep[j], 30 + (uint64_t) j);
    check(same == compared, "greedy replies equal the uncached evaluation of the same token sequences: " + std::to_string(same) + " of " + std::to_string(compared));
    std::printf("DYNCHECK %s: %d checks failed; %d of %d replies equal (%ld generated tokens); root %zu tokens, documents %zu + %zu + %zu tokens; pool page counts %s\n", fails ? "FAILED" : "ALL PASSED", fails,
                same, compared, ntok, root_t.size(), mat[0].size(), mat[1].size(), mat2.size(), have ? "checked" : "not available on this engine (skipped)");
    std::printf("DYNCHECK pools | workers hold their documents: %s | specialists ran: %s | second-level group forked: %s | group 0 ended: %s | group 1 ended: %s | end: %s\n", show(p_w).c_str(), show(p_run).c_str(),
                show(p_sub).c_str(), show(p_g0).c_str(), show(p_g1).c_str(), show(p_end).c_str());
    std::fflush(stdout);
    std::ofstream(out_dir + "/dyncheck.json") << json({{"failed", fails}, {"steps", steps}, {"equal", same}, {"compared", compared}, {"generated_compared", ntok}, {"pools_checked", have}}).dump(1) << "\n";
    sched.drop_snapshots();
    return fails ? 1 : 0;
}

static int run_cell(Engine & eng, const json & meta, const Cell & cell, const Opt & opt, const std::string & out_dir) {
    const std::string name = cell.arm + "_N" + std::to_string(cell.N) + (cell.A > 0 ? "_A" + std::to_string(cell.A) : "") + "_r" + std::to_string(cell.rep) + (opt.plan == "model" ? "_modelplan" : "") +
                             (opt.greedy ? "_greedy" : "");
    const std::string dir = out_dir + "/" + name;
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir + "/work");
    const bool auto_area = cell.arm == "auto_area" || cell.arm == "auto_area_plain";
    const bool area_arm = cell.arm == "flat_area" || cell.arm == "hier" || cell.arm == "uncached_area" || auto_area;     // the workers hold their area's documents
    const bool dyn = cell.arm == "dyn", dyn_private = cell.arm == "dyn_private";
    const bool dedup = cell.arm == "share_dedup" || cell.arm == "auto_dedup" || area_arm || dyn || dyn_private;
    const int share = cell.arm == "share" || cell.arm == "share_dedup" || cell.arm == "flat_area" || cell.arm == "hier" || dyn || dyn_private ? 0 : cell.arm == "auto" || cell.arm == "auto_dedup" || auto_area ? 1 : 2;
    // the questions of the cell: the first N (as before), or with A areas the first N/A stations of the first A districts
    std::vector<size_t> qidx;
    std::vector<std::vector<size_t>> by_area;
    if (cell.A > 0) {
        by_area.resize((size_t) cell.A);
        for (int a = 0; a < cell.A; ++a)
            for (int j = 0; j < cell.N / cell.A; ++j) {
                const std::string want = meta["areas"][(size_t) a]["questions"][(size_t) j].get<std::string>();
                for (size_t k = 0; k < meta["questions"].size(); ++k) if (meta["questions"][k]["id"] == want) { by_area[(size_t) a].push_back(k); qidx.push_back(k); }
            }
    } else {
        for (int k = 0; k < cell.N; ++k) qidx.push_back((size_t) k);
    }
    setenv("HOUSHO_PREFIX_WAIT", share == 1 ? "1" : "0", 1);    // single flight of the declared prefix: the auto arms only
    setenv("HOUSHO_PREFIX_AUTO_LCP", cell.arm == "auto_area" ? "1" : "0", 1);       // discovery of undeclared common beginnings: this arm only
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
    wc.stable_text = opt.stable;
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
    if (area_arm) {
        // the plan names areas; whether an area becomes a node (hier) or every worker evaluates its documents itself is the lead's setting
        json areas = json::array();
        for (int a = 0; a < cell.A; ++a) {
            const json & ar = meta["areas"][(size_t) a];
            json tasks = json::array();
            for (size_t k : by_area[(size_t) a]) tasks.push_back({{"id", meta["questions"][k]["id"]}, {"instructions", meta["questions"][k]["instructions"]}, {"fork", share == 0}});
            areas.push_back({{"id", ar["id"]}, {"title", ar["title"]}, {"urls", ar["urls"]}, {"tasks", tasks}});
        }
        plan = {{"areas", areas}};
    } else if (dyn) {
        // one scout per district; the documents are NOT in the plan's context: the scout acquires them during its run
        for (int a = 0; a < cell.A; ++a) {
            const json & ar = meta["areas"][(size_t) a];
            std::string ins = "Scout for " + ar["title"].get<std::string>() + ". Step 1: fetch the documents every question about this district depends on (web_fetch takes up to 4 URLs per call):";
            for (const auto & u : ar["urls"]) ins += " " + u.get<std::string>();
            ins += "\nStep 2: when you have read them, start one specialist per station with the branch tool, all in one reply (id and do exactly as listed):";
            for (size_t k : by_area[(size_t) a]) ins += "\n- " + meta["questions"][k]["id"].get<std::string>() + ": " + meta["questions"][k]["instructions"].get<std::string>();
            ins += "\nStep 3: do not answer the station questions yourself. Reply with ANSWER: delegated, SOURCES: none, STATUS: complete, NOTES: the ids you started.";
            plan.push_back({{"id", "scout-" + ar["id"].get<std::string>()}, {"instructions", ins}, {"fork", true}});
        }
    } else if (dyn_private) {
        // the same documents, read by every specialist in its own history (the HTTP requests are shared by the session cache, the K/V cannot be)
        for (int a = 0; a < cell.A; ++a) {
            const json & ar = meta["areas"][(size_t) a];
            std::string pre = "\nBefore you start, fetch the documents every question about this district depends on (web_fetch takes up to 4 URLs per call):";
            for (const auto & u : ar["urls"]) pre += " " + u.get<std::string>();
            for (size_t k : by_area[(size_t) a]) plan.push_back({{"id", meta["questions"][k]["id"]}, {"instructions", meta["questions"][k]["instructions"].get<std::string>() + pre}, {"fork", true}});
        }
    } else {
        for (size_t k : qidx) {
            const json & q = meta["questions"][k];
            plan.push_back({{"id", q["id"]}, {"instructions", q["instructions"]}, {"fork", share == 0}});
        }
    }
    AgentConfig lead = research::agent_config(true);
    lead.reasoning = opt.reasoning;
    lead.max_tokens = opt.max_tokens;
    lead.research_share = share;
    lead.research_hier = cell.arm == "hier";
    lead.research_area_prefix = auto_area;                       // layout: the area message is part of the declared prefix
    lead.research_area_tools = cell.arm == "hier" && opt.plan == "model";     // a declaration changes the system turn: only when the lead plans the areas itself
    if (opt.greedy) lead.temperature = 0.0f;                     // identity checks only; every other cell uses the model's official sampling
    lead.research_followups = opt.followups;
    lead.max_workers = cell.arm == "seq" ? 1 : cell.N + (dyn ? cell.A : 0);
    lead.research_branch = dyn;                                  // declares `branch`; a worker's specialists are forks of the worker
    lead.seed = cell.rep == 0 ? 0 : (uint64_t) cell.rep * 1000003ull;
    if (opt.plan == "model") {
        request += "Stations to cover:";
        for (size_t i = 0; i < qidx.size(); ++i) request += " " + meta["questions"][qidx[i]]["station"].get<std::string>() + (i + 1 < qidx.size() ? "," : ".");
        if (cell.arm == "hier") {
            request += "\nThe stations belong to these districts; the workers of a district all need its operating notes and the catalogue entries of its models:";
            for (int a = 0; a < cell.A; ++a) {
                const json & ar = meta["areas"][(size_t) a];
                request += "\n- " + ar["title"].get<std::string>() + ":";
                for (size_t k : by_area[(size_t) a]) request += " " + meta["questions"][k]["station"].get<std::string>();
                request += "; pages:";
                for (size_t i = 0; i < ar["urls"].size() && i < 4; ++i) request += " " + ar["urls"][i].get<std::string>();
            }
            request += "\nOpen one area per district (area: id, title, url = its pages) and post one fork per station with the id of its area (id: a short word; do: the question for that station; area), "
                       "all in one reply; then wait for the results and write the report.";
        } else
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
    int64_t kv_used_peak = 0, cells_unique_peak = 0, cells_logical_peak = 0;
    // K/V pools (dynamic cells): pages referenced and bytes in use, global and local pool apart, as the engine counts them
    // now (not Stats::kv_free, which is as of the last step). Sampled as housho-serve's status page does.
    const bool pools = true;                                      // (earlier driver versions: dynamic cells only)
    long pool_ref_peak[2] = {0, 0}, pool_ref_end[2] = {-1, -1};
    double pool_gib_peak[2] = {0, 0}, pool_saved_gib_peak[2] = {0, 0};
    auto read_pools = [&](long ref[2], double gib[2], double saved[2]) {
        const json mj = json::parse(eng.memory_report(), nullptr, false);
        if (mj.is_discarded() || !mj.contains("kv_pools")) return false;
        const char * nm[2] = {"global", "local"};
        for (int i = 0; i < 2; ++i) {
            ref[i] = 0, gib[i] = 0, saved[i] = 0;
            if (!mj["kv_pools"].contains(nm[i])) continue;
            const json & pj = mj["kv_pools"][nm[i]];
            ref[i] = pj.value("pages_referenced", 0L);
            gib[i] = (double) pj.value("gpu_bytes_in_use", (uint64_t) 0) / (1024.0 * 1024 * 1024);
            saved[i] = (double) pj.value("bytes_saved_by_sharing", (uint64_t) 0) / (1024.0 * 1024 * 1024);
        }
        return true;
    };
    int group_ended = -1;
    int64_t cells_before_end = -1, cells_after_end = -1;
    long pool_before_end[2] = {-1, -1}, pool_after_end[2] = {-1, -1};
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
            cells_unique_peak = std::max<int64_t>(cells_unique_peak, st.cells_unique);
            cells_logical_peak = std::max<int64_t>(cells_logical_peak, st.cells_logical);
            max_wait_io = std::max(max_wait_io, states[2]);
            max_running = std::max(max_running, states[1]);
            max_live = std::max(max_live, st.live_contexts);
            if (st.kv_free > 0) kv_used_peak = std::max<int64_t>(kv_used_peak, free0 - st.kv_free);
            row["kv_positions_used"] = st.kv_free > 0 ? free0 - st.kv_free : 0;
            if (pools) {
                long ref[2]; double gib[2], saved[2];
                if (read_pools(ref, gib, saved)) {
                    for (int i = 0; i < 2; ++i) pool_ref_peak[i] = std::max(pool_ref_peak[i], ref[i]), pool_gib_peak[i] = std::max(pool_gib_peak[i], gib[i]), pool_saved_gib_peak[i] = std::max(pool_saved_gib_peak[i], saved[i]);
                    row["pool"] = {{"global_pages", ref[0]}, {"local_pages", ref[1]}, {"global_gib", gib[0]}, {"local_gib", gib[1]}};
                }
            }
            if (!opt.end_group.empty() && group_ended < 0) {
                // end a group that is no longer needed: when every specialist of the named scout runs, cancel them all
                AgentId scout = 0, lead_of = 0;
                int n = 0, running = 0;
                for (const Task & t : rt.tasks()) if (t.key == opt.end_group) scout = t.worker, lead_of = t.lead;
                for (const Task & t : rt.tasks()) if (scout && t.branch_of == scout) n++, running += t.state == TaskState::Running;
                if (scout && n > 0 && running == n) {
                    long ref[2]; double gib[2], saved[2];
                    cells_before_end = sched.stats().cells_unique;
                    if (read_pools(ref, gib, saved)) pool_before_end[0] = ref[0], pool_before_end[1] = ref[1];
                    group_ended = rt.end_group(lead_of, scout);
                    for (const Task & t : rt.tasks()) if (t.branch_of == scout && t.worker > 0) rt.future(t.worker).wait();
                    for (const Task & t : rt.tasks()) if (t.key == opt.end_group && t.worker > 0) rt.future(t.worker).wait();     // the scout itself has reported by now or does so at once
                    sched.stats();
                    cells_after_end = sched.stats().cells_unique;
                    if (read_pools(ref, gib, saved)) pool_after_end[0] = ref[0], pool_after_end[1] = ref[1];
                }
            }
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
    const int64_t kv_used_end = st.kv_free > 0 ? free0 - st.kv_free : -1;     // every agent has ended: what is still held
    if (pools) { double gib[2], saved[2]; read_pools(pool_ref_end, gib, saved); }

    // ---- per worker
    json workers = json::array();
    double workers_done = 0, first_start = 1e30;
    long gen_workers = 0, prompt_submitted = lr.prompt_tokens + met.area_node_tokens, tool_calls = 0, turns = 0;     // the area nodes' messages are submitted by the runtime, once each
    double net_wait = 0;
    int done = 0, failed = 0, followups = 0;
    for (const Task & t : rt.tasks()) {
        const AgentResult & r = t.result;
        workers_done = std::max(workers_done, t.t_end);
        first_start = std::min(first_start, t.t_start);
        gen_workers += r.generated_tokens, prompt_submitted += r.prompt_tokens, tool_calls += r.tool_calls, turns += r.turns, net_wait += r.tool_s;
        done += t.state == TaskState::Done, failed += t.state != TaskState::Done, followups += t.followup;
        // the worker's timeline as hashes (identity check: with greedy sampling two arrangements must write the same
        // model output as long as what they were shown is the same); kinds as the memory store names them
        json trace = json::array();
        for (Addr a = t.addr_first; a != 0 && a <= t.addr_last; ++a) {
            Segment sg;
            if (!mem.read(a, &sg) || sg.agent != t.worker) continue;
            trace.push_back({to_string(sg.kind), research::sha256_hex(sg.text).substr(0, 16), sg.text.size()});
        }
        workers.push_back({{"key", t.key}, {"agent", t.worker}, {"state", to_string(t.state)}, {"status", r.status}, {"fork", t.fork}, {"followup", t.followup},
                           {"area", t.area}, {"area_inherited", t.area_inherited}, {"trace", trace}, {"branch_of", t.branch_of}, {"ttft_s", r.first_ttft_s},
                           {"turns", r.turns}, {"tool_calls", r.tool_calls}, {"generated", r.generated_tokens}, {"prompt_tokens", r.prompt_tokens}, {"cached_tokens", r.cached_tokens},
                           {"t_start", t.t_start - rt_start}, {"t_end", t.t_end - rt_start}, {"instructions", t.instructions}, {"wall_s", r.wall_s}, {"tool_s", r.tool_s}, {"llm_s", r.llm_s}, {"out_refs", r.out_refs},
                           {"state_s", {{"ready", r.state_s[0]}, {"running", r.state_s[1]}, {"wait_io", r.state_s[2]}}}, {"report", r.text}});
    }
    const uint64_t rows = st.prefill_tokens - st0.prefill_tokens, cached = st.cached_tokens - st0.cached_tokens, gen = st.decode_tokens - st0.decode_tokens;
    // what independent contexts would hold: what the agents submitted plus what they inherited (an area node's message is
    // inherited by its leaves, so the runtime's one submission of it is not counted a second time)
    const long logical_prompt = prompt_submitted - met.area_node_tokens + met.fork_inherited_tokens;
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
    json qids = json::array();
    for (size_t k : qidx) qids.push_back(meta["questions"][k]["id"]);
    json out = {{"cell", name}, {"arm", cell.arm}, {"N", cell.N}, {"rep", cell.rep}, {"plan", opt.plan}, {"reasoning", opt.reasoning}, {"max_tokens", opt.max_tokens},
                {"timed_out", timed_out}, {"lead_status", lr.status}, {"driver", "r4"},
                {"areas", cell.A}, {"question_ids", qids}, {"greedy", opt.greedy}, {"stable_text", opt.stable},
                // hierarchy: nodes built, leaves forked from a node, prompt tokens of the area messages submitted by the runtime (once per node)
                {"area_nodes", met.areas}, {"area_leaves", met.area_leaves}, {"area_node_tokens", met.area_node_tokens}, {"area_load_s", met.area_load_s}, {"area_prefill_s", met.area_prefill_s},
                {"kv_positions_used_end", kv_used_end}, {"cells_unique_peak", cells_unique_peak}, {"cells_logical_peak", cells_logical_peak},
                // what is still held when every agent has ended and before the driver drops the snapshots: parked prefix snapshots and the K/V cells they hold
                {"parked_snapshots_end", st.parked_snapshots}, {"cells_unique_end", st.cells_unique}, {"live_contexts_end", st.live_contexts},
                // dynamic branching: specialists forked from a worker's state, the tokens they inherited by it; K/V pools apart (peak of the samples; pages referenced at the end)
                {"branches", met.branches}, {"branch_inherited_tokens", met.branch_inherited_tokens},
                {"pool_global_pages_peak", pool_ref_peak[0]}, {"pool_local_pages_peak", pool_ref_peak[1]}, {"pool_global_gib_peak", pool_gib_peak[0]}, {"pool_local_gib_peak", pool_gib_peak[1]},
                {"pool_global_saved_gib_peak", pool_saved_gib_peak[0]}, {"pool_local_saved_gib_peak", pool_saved_gib_peak[1]},
                {"pool_global_pages_end", pool_ref_end[0]}, {"pool_local_pages_end", pool_ref_end[1]}, {"pools_sampled", pools},
                {"group_ended", group_ended}, {"cells_before_group_end", cells_before_end}, {"cells_after_group_end", cells_after_end},
                {"pool_pages_before_group_end", {pool_before_end[0], pool_before_end[1]}}, {"pool_pages_after_group_end", {pool_after_end[0], pool_after_end[1]}},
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
                // automatic hierarchy: contexts held for a common beginning nobody declared, snapshots parked there, contexts that gave up waiting
                {"prefix_auto_waits", st.prefix_auto_waits}, {"prefix_auto_parks", st.prefix_auto_parks}, {"prefix_auto_giveups", st.prefix_auto_giveups},
                {"prefix_wait_timeouts", st.prefix_wait_timeouts}, {"prefix_wait_handovers", st.prefix_wait_handovers},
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
    if (dyn || dyn_private)
        std::printf("RESEARCH-DYN %s | specialists forked from a worker's state %d (inherited %ld tokens) | K/V pools, peak of the samples: global %ld pages %.2f GiB, local %ld pages %.2f GiB; "
                    "pages referenced after every agent ended: global %ld local %ld | device memory peak %.2f GiB | group ended %d: cells %lld -> %lld, pool pages global %ld -> %ld local %ld -> %ld\n",
                    name.c_str(), met.branches, met.branch_inherited_tokens, pool_ref_peak[0], pool_gib_peak[0], pool_ref_peak[1], pool_gib_peak[1], pool_ref_end[0], pool_ref_end[1],
                    (double) gpu_mem_peak / (1024.0 * 1024 * 1024), group_ended, (long long) cells_before_end, (long long) cells_after_end, pool_before_end[0], pool_after_end[0], pool_before_end[1], pool_after_end[1]);
    std::printf("RESEARCH-PREFIX %s | declared prefix: held %llu, served by the creator %llu, snapshot hits %llu, time-outs %llu, handovers %llu | undeclared common beginning (AUTO_LCP %s): held %llu, snapshots parked %llu, gave up %llu | "
                "K/V pools, peak of the samples: global %ld pages %.2f GiB, local %ld pages %.2f GiB; referenced after every agent ended: global %ld local %ld\n",
                name.c_str(), (unsigned long long) st.prefix_waits, (unsigned long long) st.prefix_wait_hits, (unsigned long long) st.snapshot_hits, (unsigned long long) st.prefix_wait_timeouts,
                (unsigned long long) st.prefix_wait_handovers, getenv("HOUSHO_PREFIX_AUTO_LCP") ? getenv("HOUSHO_PREFIX_AUTO_LCP") : "-", (unsigned long long) st.prefix_auto_waits,
                (unsigned long long) st.prefix_auto_parks, (unsigned long long) st.prefix_auto_giveups, pool_ref_peak[0], pool_gib_peak[0], pool_ref_peak[1], pool_gib_peak[1], pool_ref_end[0], pool_ref_end[1]);
    if (cell.A > 0)
        std::printf("RESEARCH-AREAS %s | areas %d, nodes %d, leaves forked from a node %d | area messages submitted by the runtime %ld tokens (load %.2f s, node prefill %.2f s) | "
                    "K/V cells peak unique %lld logical %lld | K/V positions used: peak %lld, after every agent ended %lld\n",
                    name.c_str(), cell.A, met.areas, met.area_leaves, met.area_node_tokens, met.area_load_s, met.area_prefill_s, (long long) cells_unique_peak, (long long) cells_logical_peak,
                    (long long) kv_used_peak, (long long) kv_used_end);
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
    bool lifecheck = false, dyncheck = false;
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
        else if (a == "--greedy") opt.greedy = true;
        else if (a == "--stable") opt.stable = true;
        else if (a == "--lifecheck") lifecheck = true;
        else if (a == "--dyncheck") dyncheck = true;
        else if (a == "--end-group") opt.end_group = val();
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
                c.arm = v[0], c.N = atoi(v[1].c_str()), c.rep = v.size() > 2 ? atoi(v[2].c_str()) : 0, c.A = v.size() > 3 ? atoi(v[3].c_str()) : 0;
                const bool area_arm = c.arm == "flat_area" || c.arm == "hier" || c.arm == "uncached_area" || c.arm == "dyn" || c.arm == "dyn_private" || c.arm == "auto_area" || c.arm == "auto_area_plain";
                if (c.arm != "seq" && c.arm != "indep" && c.arm != "share" && c.arm != "share_dedup" && c.arm != "auto" && c.arm != "auto_dedup" && !area_arm) { std::fprintf(stderr, "unknown arm %s\n", c.arm.c_str()); return 2; }
                if (area_arm && c.A <= 0) { std::fprintf(stderr, "cell %s: an area arm needs arm:N:rep:A\n", one.c_str()); return 2; }
                if (c.A > 0 && (c.A > 8 || c.N % c.A != 0 || c.N / c.A > 8)) { std::fprintf(stderr, "cell %s: A areas (at most 8) of N/A stations each (at most 8)\n", one.c_str()); return 2; }
                cells.push_back(c);
            }
        } else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    const json meta = json::parse(slurp(meta_path), nullptr, false);
    if (meta.is_discarded() || !meta.contains("questions") || (cells.empty() && !lifecheck && !dyncheck)) { std::fprintf(stderr, "cannot read the meta file, or no cells\n"); return 2; }
    int N_max = lifecheck || dyncheck ? 16 : 0;
    for (const Cell & c : cells) N_max = std::max(N_max, c.N);
    for (const Cell & c : cells) if (c.A > 0 && (!meta.contains("areas") || (int) meta["areas"].size() < c.A)) { std::fprintf(stderr, "the meta file has no %d areas\n", c.A); return 2; }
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
    if (lifecheck) rc |= run_lifecheck(eng, meta, out_dir);
    if (dyncheck) rc |= run_dyncheck(eng, meta, out_dir);
    for (const Cell & c : cells) rc |= run_cell(eng, meta, c, opt, out_dir);
    return rc;
}
