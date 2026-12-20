// housho-serve: one process, one copy of the model weights, many independent agent sessions.
//
// An evaluation harness (Harbor and the like) owns the task containers. It opens a session here with the task's
// instruction, then relays the commands the agents want to run to the task's container and posts the output back:
//
//   POST   /v1/sessions                 {"instruction": ..., "workspace": "/app", ...options}  -> {"id": ...}
//   GET    /v1/sessions/<id>/next?wait=30   -> {"type":"exec","call_id":N,"command":...,"timeout_s":...}
//                                              {"type":"done","result":{...}}   or   {"type":"idle"}
//   POST   /v1/sessions/<id>/result     {"call_id": N, "exit_code": 0, "output": "..."}
//   GET    /v1/sessions/<id>            status, accounting and the execution trace
//   DELETE /v1/sessions/<id>            cancel and forget
//   GET    /v1/stats                    scheduler, GPU and energy counters
//   POST   /v1/chat/completions         OpenAI-compatible text completion for third-party harnesses (baseline)
//
// Every session has its own Runtime, its own persistent memory directory and its own contexts; all of them decode
// through the one Scheduler, so their tokens share batches. Nothing of a session runs on this host: file tools and
// commands are executed by the harness in the task's environment. Sessions beyond the sequence capacity wait in
// a queue (admission control) instead of failing.
#include "housho/agent.h"
#include "housho/engine.h"
#include "housho/telemetry.h"

#include <httplib.h>
#include <set>
#include <nlohmann/json.hpp>

#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <thread>

using namespace housho;
using json = nlohmann::json;

namespace {

struct ExecReq {
    int id;
    std::string command;
    int timeout_s;
};

struct Session {
    std::string id;
    json options;
    std::string state = "queued";        // queued, running, done
    int places = 1;                      // sequences reserved for it
    std::vector<long> exp_shown;         // experience records listed to the agent at the start
    long exp_written = 0;
    std::string exp_digest;              // digest of the experience store when the session began
    std::unique_ptr<MemoryStore> mem;
    std::unique_ptr<Runtime> rt;
    AgentId agent = 0;
    std::thread th;
    std::mutex mu;
    std::condition_variable cv;
    std::deque<ExecReq> out;                                       // commands waiting for the harness
    std::map<int, std::pair<bool, std::pair<int, std::string>>> answers;   // call id -> (arrived, result)
    int next_call = 1;
    bool cancelled = false;
    AgentResult result;
    RuntimeMetrics metrics;
    json trace = json::array();
    double exec_s = 0;
    long exec_calls = 0;
    Clock::time_point t_created = Clock::now(), t_start = Clock::now(), t_end = Clock::now();
    double energy_j0 = 0, energy_j1 = 0;
    Stats st0, st1;
};

struct Server {
    Engine * eng = nullptr;
    Scheduler * sched = nullptr;
    GpuMonitor * gpu = nullptr;
    std::string data_dir;
    ExperienceStore * experience = nullptr;
    int capacity = 0;                    // sequences sessions may use together
    std::mutex mu;
    std::condition_variable cv;
    std::map<std::string, std::shared_ptr<Session>> sessions;
    int used = 0;
    std::atomic<long> seq{1};
    std::atomic<double> energy_j{0};
    std::atomic<bool> stop{false};
    int64_t kv_total = 0;                // positions of the KV pool when empty
    long admission_waits = 0;
    Clock::time_point t0 = Clock::now();
};

std::string cut_utf8(const std::string & s, size_t n) {
    if (s.size() <= n) return s;
    size_t e = n;
    while (e > 0 && ((unsigned char) s[e] & 0xC0) == 0x80) e--;
    return s.substr(0, e);
}

// Text that may hold arbitrary bytes (command output) as valid UTF-8 for JSON.
std::string clean(const std::string & s) { return json(s).dump(-1, ' ', false, json::error_handler_t::replace); }

json result_json(Server & S, Session & s) {
    // while the session runs: the runtime's live counters (the agent's own result arrives at the end)
    const bool live = s.state == "running" && s.rt;
    const AgentResult & r = s.result;
    const RuntimeMetrics m = live ? s.rt->metrics() : s.metrics;
    const double wall = std::chrono::duration<double>((s.state == "done" ? s.t_end : Clock::now()) - s.t_start).count();
    json j = {
        {"status", r.status}, {"final_text", json::parse(clean(r.text))}, {"wall_s", wall}, {"turns", r.turns}, {"tool_calls", r.tool_calls},
        {"generated_tokens", live ? s.rt->generated_used() : m.lead_generated + m.worker_generated}, {"lead_generated", m.lead_generated}, {"worker_generated", m.worker_generated},
        {"lead_prompt_tokens", r.prompt_tokens}, {"lead_cached_tokens", r.cached_tokens}, {"worker_prefill_tokens", m.worker_prefill},
        {"fork_inherited_tokens", m.fork_inherited_tokens}, {"forks", m.forks}, {"spawns", m.spawns}, {"tasks", m.tasks}, {"tasks_done", m.tasks_done},
        {"tasks_failed", m.tasks_failed}, {"workers_peak", m.workers_peak}, {"compactions", r.compactions}, {"rereads", r.rereads},
        {"budget_grows", r.budget_grows}, {"stalls", r.stalls}, {"pages_used", r.pages_used}, {"pages_unused", r.pages_unused},
        {"files_kept", r.files_kept}, {"avoided_read_chars", r.avoided_read_chars}, {"page_build_s", r.page_build_s}, {"rebuild_s", r.rebuild_s},
        {"thought_forks", r.thought_forks}, {"branches", r.branches}, {"branches_stopped", r.branches_stopped}, {"branches_pruned", r.branches_pruned}, {"exp_shown", s.exp_shown}, {"exp_store", s.exp_digest}, {"exp_reads", r.exp_reads}, {"exp_searches", r.exp_searches}, {"exp_written", s.exp_written},
        {"lesson_tokens", r.lesson_tokens}, {"think_closes", r.think_closes}, {"think_long_turns", r.think_long_turns}, {"think_raises", r.think_raises}, {"probes", r.probes}, {"probes_unreadable", r.probes_unreadable}, {"probe_closes_ready", r.probe_closes_ready}, {"probe_closes_regress", r.probe_closes_regress}, {"probe_closes_stale", r.probe_closes_stale}, {"probe_kept", r.probe_kept}, {"probe_tokens", r.probe_tokens}, {"probe_continues", r.probe_continues}, {"probe_raises", r.probe_raises}, {"probe_skipped", r.probe_skipped}, {"probe_fork_s", r.probe_fork_s}, {"probe_gen_s", r.probe_gen_s}, {"probe_prompt_tokens", r.probe_prompt_tokens}, {"think_tier_turns", std::vector<int>(r.think_tier_turns, r.think_tier_turns + 5)}, {"air_hints", r.air_hints}, {"air_long", r.air_long}, {"air_forks", r.air_forks}, {"air_fork_no_room", r.air_fork_no_room}, {"think_checkpoints", r.think_checkpoints}, {"think_extends", r.think_extends}, {"think_loops", r.think_loops},
        {"answer_extends", r.answer_extends}, {"errors", [&] { json a = json::array(); for (const auto & e : r.errors) a.push_back(json::parse(clean(e))); return a; }()}, {"branch_plans", r.branch_plans}, {"branch_state_adopted", r.branch_state_adopted},
        {"branch_prompt", r.branch_prompt}, {"pf_initial", r.pf_initial}, {"pf_tool", r.pf_tool}, {"pf_mem", r.pf_mem}, {"pf_strip", r.pf_strip}, {"pf_fork", r.pf_fork}, {"pf_other", r.pf_other},
        {"compact_reused", r.compact_reused}, {"think_stripped", r.think_stripped}, {"think_strips", r.think_strips}, {"compact_evaluated", r.compact_evaluated}, {"reread_chars", r.reread_chars}, {"think_tokens", r.think_tokens}, {"branches_restarted", r.branches_restarted}, {"branch_generated", r.branch_generated},
        {"branch_inherited", r.branch_inherited}, {"branch_s", r.branch_s}, {"branch_adopted", r.branch_adopted}, {"context_budget", r.context_budget}, {"mem_calls", r.mem_calls}, {"cutoffs", r.cutoffs},
        {"repeat_calls", m.repeat_calls}, {"llm_s", r.llm_s}, {"exec_s", s.exec_s}, {"exec_calls", s.exec_calls}, {"lead_wait_s", m.lead_wait_s},
        {"tok_code", m.tok_code}, {"tok_plan", m.tok_plan}, {"tok_tool", m.tok_tool}, {"tok_coord", m.tok_coord}, {"tok_mem", m.tok_mem},
        {"tok_discard", m.tok_discard}, {"tok_rewrite", m.tok_rewrite}, {"failed_task_tokens", m.failed_task_tokens},
        // Device-wide while the session ran: with several sessions at once these overlap and must not be summed.
        {"device_energy_j", (s.state == "done" ? s.energy_j1 : S.energy_j.load()) - s.energy_j0},
        {"device_decode_tokens", (long) (s.st1.decode_tokens - s.st0.decode_tokens)}, {"device_prefill_tokens", (long) (s.st1.prefill_tokens - s.st0.prefill_tokens)},
        {"device_busy_s", s.st1.busy_s - s.st0.busy_s},
    };
    return j;
}

void run_session(Server & S, std::shared_ptr<Session> sp) {
    Session & s = *sp;
    {   // admission: wait for room
        std::unique_lock<std::mutex> lk(S.mu);
        // room in sequence places, and in the KV pool: a new task waits while less than a tenth of the pool is free
        // or contexts are already set aside for memory (unless nothing else is running)
        for (;;) {
            if (s.cancelled || S.stop) break;
            if (S.used + s.places <= S.capacity) {
                if (S.used == 0) break;
                lk.unlock();
                const Stats st = S.sched->stats();
                lk.lock();
                if (st.mem_waiting == 0 && st.kv_free > S.kv_total / 10 && S.used + s.places <= S.capacity) break;
                S.admission_waits++;
            }
            S.cv.wait_for(lk, std::chrono::seconds(5));
        }
        if (s.cancelled || S.stop) {
            std::lock_guard<std::mutex> l2(s.mu);
            s.state = "done";
            s.result.status = "cancelled";
            s.t_start = s.t_end = Clock::now();
            s.cv.notify_all();
            return;
        }
        S.used += s.places;
    }
    const json & o = s.options;
    RuntimeConfig rc;
    rc.workspace = o.value("workspace", std::string("/app"));
    rc.run_timeout_s = o.value("run_timeout_s", 120);
    rc.verify_command = o.value("verify_command", std::string());
    rc.project = atoi(s.id.c_str() + 1);
    rc.policy = o.value("policy", std::string("cp")) == "fifo" ? Policy::Fifo : Policy::CriticalPath;
    rc.remote_exec = [&S, &s](const std::string & command, int timeout_s) -> std::pair<int, std::string> {
        const auto t0 = Clock::now();
        std::unique_lock<std::mutex> lk(s.mu);
        if (s.cancelled) return {-1, "session cancelled"};
        const int id = s.next_call++;
        s.out.push_back({id, command, timeout_s});
        s.answers[id] = {false, {-1, ""}};
        s.cv.notify_all();
        // the harness enforces the command's timeout; this wait only covers a harness that went away
        const bool got = s.cv.wait_for(lk, std::chrono::seconds(timeout_s + 300), [&] { return s.answers[id].first || s.cancelled; });
        std::pair<int, std::string> r = got && !s.cancelled ? s.answers[id].second : std::make_pair(-1, std::string("no answer from the harness"));
        s.answers.erase(id);
        const double dt = std::chrono::duration<double>(Clock::now() - t0).count();
        s.exec_s += dt;
        s.exec_calls++;
        s.trace.push_back({{"t", std::chrono::duration<double>(t0 - s.t_start).count()}, {"dur_s", dt}, {"command", json::parse(clean(cut_utf8(command, 4000)))},
                           {"exit_code", r.first}, {"output_bytes", r.second.size()}, {"output_head", json::parse(clean(cut_utf8(r.second, 2000)))}});
        return r;
    };
    AgentConfig ac;
    const int agents = o.value("agents", 1);             // 1: single agent; N > 1: up to N-1 workers; 0: the runtime decides
    ac.can_spawn = agents != 1;
    ac.max_workers = agents > 1 ? agents - 1 : 0;
    ac.context_budget = o.value("context_budget", 12000);
    ac.keep_recent = o.value("keep_recent", ac.context_budget > 0 ? ac.context_budget / 4 : 3000);
    ac.context_budget_max = o.value("context_budget_max", 0);
    ac.file_pages = o.value("file_pages", false);
    ac.working_memory = o.value("working_memory", false);
    ac.file_prefetch = o.value("file_prefetch", false);
    ac.stall_turns = o.value("stall_turns", 0);
    ac.thought_branches = o.value("thought_branches", 0);
    ac.branch_share_state = o.value("branch_share_state", true);
    ac.verifier_search = o.value("verifier_search", false);
    ac.branch_stall_turns = o.value("branch_stall_turns", 8);
    ac.branch_temperature = o.value("branch_temperature", 0.7f);
    ac.memory_tools = o.value("memory_tools", true);
    ac.engramer = o.value("engramer", false);
    ac.max_turns = o.value("max_turns", 500);
    // experience memory: "off", "read" (tools and an index of matching records), "write" (a record of this session
    // is added at its end), "both". `experience_source` names the task; a task never sees records of its own source.
    const std::string xp = S.experience ? o.value("experience", std::string("off")) : std::string("off");
    const bool xp_read = xp == "read" || xp == "both", xp_write = xp == "write" || xp == "both";
    const std::string xp_source = o.value("experience_source", std::string());
    // Comparison conditions. experience_kinds: "all", "episode" (raw records of attempts), "strategy" (what was
    // distilled from them). experience_view: "tools" (the agent searches and opens records itself; the start of the
    // task lists the matches) or "shown" (control: the runtime puts the best matching records into the task text
    // once and the agent has no experience tools).
    const std::string xp_kinds = o.value("experience_kinds", std::string("all"));
    const std::string xp_kind = xp_kinds == "all" ? std::string() : xp_kinds;
    const bool xp_shown = o.value("experience_view", std::string("tools")) == "shown";
    rc.experience = xp_read && !xp_shown ? S.experience : nullptr;
    rc.experience_exclude = xp_source;
    rc.experience_kind = xp_kind;
    ac.experience_tools = xp_read && !xp_shown;
    ac.experience_lesson = xp_write;
    ac.max_tokens = o.value("max_tokens", 4000);
    ac.think_budget = o.value("think_budget", 0);
    ac.think_adaptive = o.value("think_adaptive", false);
    ac.think_action = o.value("think_action", false);
    ac.adaptive_runtime = o.value("adaptive_runtime", false);
    ac.think_dynamic = o.value("think_dynamic", false);
    ac.think_loop_detect = o.value("think_loop_detect", true);
    ac.think_raise = o.value("think_raise", true);
    ac.think_answer_reserve = o.value("think_answer_reserve", 0);
    ac.think_probe = o.value("think_probe", false);
    ac.think_probe_interval = o.value("think_probe_interval", 0);
    ac.think_probe_on_stall = o.value("think_probe_on_stall", false);
    ac.air_stall = o.value("air_stall", 3);
    ac.think_action_long = o.value("think_action_long", 4096);
    ac.thought_branches_max = o.value("thought_branches_max", 8);
    ac.branch_target_batch = o.value("branch_target_batch", std::max(2, S.capacity - 6));    // never more contexts than sequences
    ac.branch_diversify = o.value("branch_diversify", false);
    ac.branch_adopt_state = o.value("branch_adopt_state", false);
    ac.compact_target = o.value("compact_target", 1.0f);
    ac.stable_prefix = o.value("stable_prefix", false);
    ac.strip_thinking = o.value("strip_thinking", false);
    ac.think_budget_max = o.value("think_budget_max", 16000);
    ac.answer_budget_max = o.value("answer_budget_max", 12000);
    ac.temperature = o.value("temperature", 0.0f);
    ac.reasoning = o.value("reasoning", std::string("low"));
    ac.tool_output_chars = o.value("tool_output_chars", 6000);
    ac.role = o.value("role", std::string());
    std::string status;
    try {
        std::filesystem::create_directories(S.data_dir + "/" + s.id + "/memory");
        s.mem.reset(new MemoryStore(S.data_dir + "/" + s.id + "/memory"));
        s.rt.reset(new Runtime(*S.sched, *s.mem, rc));
        s.rt->set_budget(o.value("token_budget", 0L), o.value("time_budget_s", 0.0), o.value("tool_budget", 0L));
        {
            std::lock_guard<std::mutex> lk(s.mu);
            s.state = "running";
            s.t_start = Clock::now();
            s.energy_j0 = S.energy_j.load();
            s.st0 = S.sched->stats();
        }
        std::string instruction = o.value("instruction", std::string());
        const std::string goal = instruction;
        if (xp_read || xp_write) s.exp_digest = S.experience->digest() + (S.experience->frozen() ? " frozen" : "");
        if (xp_read) {
            // The runtime looks the task text up itself (no query is generated); the agent decides what to open.
            const auto hits = S.experience->search(goal, 3, xp_source, xp_kind);
            for (const auto & h : hits) s.exp_shown.push_back(h.id);
            if (!hits.empty() && xp_shown) {
                std::string txt;
                const size_t each = (size_t) o.value("experience_shown_chars", 9000) / hits.size();
                for (const auto & h : hits) {
                    Experience e;
                    if (S.experience->get(h.id, &e)) txt += "\n--- record " + std::to_string(h.id) + " ---\n" + ExperienceStore::render(e, each);
                }
                instruction += "\n\n[Runtime: records from earlier, different tasks that share words with this one. They are not solutions to this task; "
                               "use what applies.\n" + txt + "]";
            } else if (!hits.empty())
                instruction += "\n\n[Runtime: the experience archive has strategies and records from earlier, different tasks that share words with "
                               "this one. Open one with exp_read if it looks useful; they are not solutions to this task.\n" + ExperienceStore::render_hits(hits) + "]";
        }
        s.agent = s.rt->spawn(0, instruction, ac);
        AgentResult r = s.rt->join(s.agent);
        if (xp_write) {
            Experience e = s.rt->experience_record(s.agent);
            e.source = xp_source;
            e.goal = cut_utf8(goal, 3000);
            e.checkpoint = "session " + s.id + " (archived timeline in its memory directory)";
            s.exp_written = S.experience->add(e);
        }
        std::lock_guard<std::mutex> lk(s.mu);
        s.result = r;
        s.metrics = s.rt->metrics();
    } catch (const std::exception & e) {
        std::lock_guard<std::mutex> lk(s.mu);
        s.result.status = std::string("error: ") + e.what();
    }
    {
        std::lock_guard<std::mutex> lk(s.mu);
        s.t_end = Clock::now();
        s.energy_j1 = S.energy_j.load();
        s.st1 = S.sched->stats();
        s.state = "done";
        s.cv.notify_all();
        json rec = {{"id", s.id}, {"options", s.options}, {"result", result_json(S, s)}, {"trace", s.trace}};
        rec["options"].erase("instruction");
        std::ofstream(S.data_dir + "/" + s.id + "/session.json") << rec.dump(1);
    }
    s.rt.reset();                                                 // ends its agents and releases their contexts
    {
        std::lock_guard<std::mutex> lk(S.mu);
        S.used -= s.places;
        S.cv.notify_all();
    }
}

// The tool-call syntax the model was trained with (the same one HOUSHO's own agents use), for harnesses that use
// the OpenAI function-calling API.
std::string tools_block(const json & tools) {
    std::string t = "# Tools\n\nYou have access to the following functions:\n\n<tools>";
    for (const auto & tool : tools) t += "\n" + tool.dump();
    t += "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n"
         "<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\n"
         "that can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n"
         "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
         "- Required parameters MUST be specified\n"
         "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
         "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n"
         "</IMPORTANT>";
    return t;
}

std::string message_text(const json & m) {
    std::string text;
    if (m.contains("content") && m["content"].is_string()) text = m["content"].get<std::string>();
    else if (m.contains("content") && m["content"].is_array())
        for (const auto & part : m["content"]) if (part.value("type", std::string()) == "text") text += part.value("text", std::string());
    return text;
}

std::string chatml(const json & messages, const json & tools) {
    std::string p;
    bool sys_done = false;
    const bool have_tools = tools.is_array() && !tools.empty();
    auto system = [&](const std::string & text) {
        p += "<|im_start|>system\n" + (have_tools ? tools_block(tools) + (text.empty() ? "" : "\n\n" + text) : text) + "<|im_end|>\n";
        sys_done = true;
    };
    std::string tool_run;                                        // consecutive tool results go into one user turn
    auto flush_tools = [&] {
        if (!tool_run.empty()) p += "<|im_start|>user" + tool_run + "<|im_end|>\n";
        tool_run.clear();
    };
    for (const auto & m : messages) {
        std::string role = m.value("role", std::string("user"));
        std::string text = message_text(m);
        if (role == "developer") role = "system";
        if (role == "tool") { tool_run += "\n<tool_response>\n" + text + "\n</tool_response>"; continue; }
        flush_tools();
        if (role == "system") {
            if (!sys_done) system(text); else p += "<|im_start|>system\n" + text + "<|im_end|>\n";
            continue;
        }
        if (!sys_done && have_tools) system("");
        if (role == "assistant" && m.contains("tool_calls") && m["tool_calls"].is_array()) {
            for (const auto & tc : m["tool_calls"]) {
                const json & f = tc["function"];
                json args = json::parse(f.value("arguments", std::string("{}")), nullptr, false);
                text += std::string(text.empty() ? "" : "\n\n") + "<tool_call>\n<function=" + f.value("name", std::string()) + ">\n";
                if (args.is_object())
                    for (auto it = args.begin(); it != args.end(); ++it)
                        text += "<parameter=" + it.key() + ">\n" + (it.value().is_string() ? it.value().get<std::string>() : it.value().dump()) + "\n</parameter>\n";
                text += "</function>\n</tool_call>";
            }
        }
        p += "<|im_start|>" + role + "\n" + text + "<|im_end|>\n";
    }
    flush_tools();
    return p;
}

// <tool_call><function=name><parameter=k>v</parameter>...</function></tool_call> blocks of a reply, as OpenAI
// tool_calls; *rest receives the text before the first call.
json parse_tool_calls(const std::string & text, const json & tools, std::string * rest, long * seq) {
    json calls = json::array();
    size_t at = text.find("<tool_call>");
    *rest = at == std::string::npos ? text : text.substr(0, at);
    while (at != std::string::npos) {
        const size_t fb = text.find("<function=", at);
        if (fb == std::string::npos) break;
        const size_t fe = text.find('>', fb);
        const size_t end = text.find("</function>", fb);
        if (fe == std::string::npos || end == std::string::npos) break;
        const std::string name = text.substr(fb + 10, fe - fb - 10);
        json schema = json::object();
        for (const auto & t : tools)
            if (t.contains("function") && t["function"].value("name", std::string()) == name && t["function"].contains("parameters"))
                schema = t["function"]["parameters"].value("properties", json::object());
        json args = json::object();
        size_t pb = text.find("<parameter=", fe);
        while (pb != std::string::npos && pb < end) {
            const size_t pe = text.find('>', pb);
            const size_t pc = text.find("</parameter>", pe);
            if (pe == std::string::npos || pc == std::string::npos || pc > end) break;
            const std::string key = text.substr(pb + 11, pe - pb - 11);
            std::string val = text.substr(pe + 1, pc - pe - 1);
            if (!val.empty() && val.front() == '\n') val.erase(0, 1);
            if (!val.empty() && val.back() == '\n') val.pop_back();
            const std::string type = schema.contains(key) ? schema[key].value("type", std::string("string")) : "string";
            json v = type == "string" ? json() : json::parse(val, nullptr, false);
            args[key] = (type == "string" || v.is_discarded()) ? json::parse(clean(val)) : v;
            pb = text.find("<parameter=", pc);
        }
        calls.push_back({{"id", "call_" + std::to_string((*seq)++)}, {"type", "function"}, {"function", {{"name", name}, {"arguments", args.dump()}}}});
        at = text.find("<tool_call>", end);
    }
    return calls;
}

}  // namespace

int main(int argc, char ** argv) {
    std::string experience_dir;
    EngineConfig ec;
    ec.kv_unified = false;
    ec.quiet = true;
    int seqs = 16, ctx_per_seq = 32768, port = 8088, snapshots = 4;
    std::string host = "127.0.0.1", data_dir = "serve-data";
    SchedConfig sc;
    for (int i = 1; i < argc; ++i) {
        auto is = [&](const char * n) { return !strcmp(argv[i], n) && i + 1 < argc; };
        if (is("--model")) ec.model_path = argv[++i];
        else if (is("--seqs")) seqs = atoi(argv[++i]);
        else if (is("--ctx-per-seq")) ctx_per_seq = atoi(argv[++i]);
        else if (is("--port")) port = atoi(argv[++i]);
        else if (is("--host")) host = argv[++i];
        else if (is("--data")) data_dir = argv[++i];
        else if (is("--prefill-chunk")) sc.prefill_chunk = atoi(argv[++i]);
        else if (is("--target-step-ms")) sc.target_step_ms = (float) atof(argv[++i]);   // decode first: bound on a step while contexts generate
        else if (is("--prefill-policy")) sc.prefill_policy = atoi(argv[++i]);     // 0 equal shares, 1 shortest remaining first
        else if (is("--snapshots")) snapshots = atoi(argv[++i]);
        else if (is("--experience")) experience_dir = argv[++i];     // directory of the experience store (shared by all sessions)
        else { std::fprintf(stderr, "unknown argument %s\n", argv[i]); return 2; }
    }
    if (ec.model_path.empty()) {
        std::fprintf(stderr, "usage: %s --model <gguf> [--seqs N] [--ctx-per-seq N] [--host H] [--port P] [--data DIR]\n", argv[0]);
        return 2;
    }
    ec.n_seq_max = seqs;
    ec.n_ctx = seqs * ctx_per_seq;
    sc.max_snapshots = snapshots;
    std::filesystem::create_directories(data_dir);
    Engine eng(ec);
    Scheduler sched(eng, sc);
    GpuMonitor gpu;
    gpu.start(200);
    gpu.start_log(data_dir + "/telemetry.csv", 500, [&sched] { return sched.generated(); });
    Server S;
    S.eng = &eng;
    S.sched = &sched;
    S.gpu = &gpu;
    S.data_dir = data_dir;
    std::unique_ptr<ExperienceStore> xp_store;
    if (!experience_dir.empty()) {
        xp_store.reset(new ExperienceStore(experience_dir));
        S.experience = xp_store.get();
    }
    S.capacity = std::max(1, seqs - snapshots);
    S.kv_total = sched.stats().kv_free;
    if (S.kv_total <= 0) S.kv_total = (int64_t) seqs * ctx_per_seq;
    std::thread energy([&] {                                      // integrate board power
        auto last = Clock::now();
        while (!S.stop) {
            std::this_thread::sleep_for(std::chrono::milliseconds(250));
            const auto now = Clock::now();
            S.energy_j.store(S.energy_j.load() + gpu.read().power_mw / 1000.0 * std::chrono::duration<double>(now - last).count());
            last = now;
        }
    });

    httplib::Server http;
    http.new_task_queue = [] { return new httplib::ThreadPool(96); };
    auto find = [&](const std::string & id) -> std::shared_ptr<Session> {
        std::lock_guard<std::mutex> lk(S.mu);
        auto it = S.sessions.find(id);
        return it == S.sessions.end() ? nullptr : it->second;
    };
    auto bad = [](httplib::Response & res, int code, const std::string & msg) {
        res.status = code;
        res.set_content(json({{"error", msg}}).dump(), "application/json");
    };

    http.Post("/v1/sessions", [&](const httplib::Request & req, httplib::Response & res) {
        json o = json::parse(req.body, nullptr, false);
        if (o.is_discarded() || !o.contains("instruction")) return bad(res, 400, "body must be JSON with an instruction");
        auto s = std::make_shared<Session>();
        s->id = "s" + std::to_string(S.seq.fetch_add(1));
        s->options = o;
        const int agents = o.value("agents", 1);
        // a thought fork needs a place per branch and one for the kept state
        s->places = std::min(S.capacity, (agents == 1 ? 1 : agents > 1 ? agents : 5) + (o.value("thought_branches", 0) > 1 ? o.value("thought_branches", 0) * (o.value("verifier_search", false) ? 2 : 1) + 1 : 0));
        {
            std::lock_guard<std::mutex> lk(S.mu);
            S.sessions[s->id] = s;
        }
        s->th = std::thread(run_session, std::ref(S), s);
        s->th.detach();
        res.set_content(json({{"id", s->id}, {"places", s->places}}).dump(), "application/json");
    });
    http.Get(R"(/v1/sessions/([a-z0-9]+)/next)", [&](const httplib::Request & req, httplib::Response & res) {
        auto s = find(req.matches[1]);
        if (!s) return bad(res, 404, "no such session");
        const int wait = req.has_param("wait") ? atoi(req.get_param_value("wait").c_str()) : 30;
        std::unique_lock<std::mutex> lk(s->mu);
        s->cv.wait_for(lk, std::chrono::seconds(std::max(0, std::min(wait, 120))), [&] { return !s->out.empty() || s->state == "done"; });
        if (!s->out.empty()) {
            const ExecReq r = s->out.front();
            s->out.pop_front();
            res.set_content(json({{"type", "exec"}, {"call_id", r.id}, {"command", json::parse(clean(r.command))}, {"timeout_s", r.timeout_s}}).dump(), "application/json");
        } else if (s->state == "done") {
            res.set_content(json({{"type", "done"}, {"result", result_json(S, *s)}}).dump(), "application/json");
        } else {
            res.set_content(json({{"type", "idle"}, {"state", s->state}}).dump(), "application/json");
        }
    });
    http.Post(R"(/v1/sessions/([a-z0-9]+)/result)", [&](const httplib::Request & req, httplib::Response & res) {
        auto s = find(req.matches[1]);
        if (!s) return bad(res, 404, "no such session");
        json o = json::parse(req.body, nullptr, false);
        if (o.is_discarded() || !o.contains("call_id")) return bad(res, 400, "body must be JSON with call_id");
        std::lock_guard<std::mutex> lk(s->mu);
        auto it = s->answers.find(o["call_id"].get<int>());
        if (it == s->answers.end()) return bad(res, 409, "no such pending call");
        it->second = {true, {o.value("exit_code", -1), o.value("output", std::string())}};
        s->cv.notify_all();
        res.set_content("{}", "application/json");
    });
    http.Get(R"(/v1/sessions/([a-z0-9]+))", [&](const httplib::Request & req, httplib::Response & res) {
        auto s = find(req.matches[1]);
        if (!s) return bad(res, 404, "no such session");
        std::lock_guard<std::mutex> lk(s->mu);
        json j = {{"id", s->id}, {"state", s->state}, {"trace", s->trace}};
        if (s->state != "queued") j["result"] = result_json(S, *s);
        res.set_content(j.dump(), "application/json");
    });
    // Operator stop: the agent is cancelled, the session stays, and the harness receives its result as usual.
    http.Post(R"(/v1/sessions/([a-z0-9]+)/stop)", [&](const httplib::Request & req, httplib::Response & res) {
        auto s = find(req.matches[1]);
        if (!s) return bad(res, 404, "no such session");
        if (s->rt && s->agent) s->rt->cancel(s->agent);
        res.set_content("{}", "application/json");
    });
    http.Delete(R"(/v1/sessions/([a-z0-9]+))", [&](const httplib::Request & req, httplib::Response & res) {
        auto s = find(req.matches[1]);
        if (!s) return bad(res, 404, "no such session");
        {
            std::lock_guard<std::mutex> lk(s->mu);
            s->cancelled = true;
            s->cv.notify_all();
        }
        if (s->rt && s->agent) s->rt->cancel(s->agent);
        S.cv.notify_all();
        {   // wait for it to end so that its sequences are free before the caller starts the next task
            std::unique_lock<std::mutex> lk(s->mu);
            s->cv.wait_for(lk, std::chrono::seconds(120), [&] { return s->state == "done"; });
        }
        std::lock_guard<std::mutex> lk(S.mu);
        S.sessions.erase(s->id);
        res.set_content("{}", "application/json");
    });
    // Strategies: the model reads groups of related episode records and writes what they have in common, in a
    // fixed form. Run once after the training tasks and before the store is frozen.
    http.Post("/v1/experience/consolidate", [&](const httplib::Request & req, httplib::Response & res) {
        if (!S.experience) { bad(res, 404, "no experience store"); return; }
        if (S.experience->frozen()) { bad(res, 409, "the store is frozen"); return; }
        json o = json::parse(req.body.empty() ? "{}" : req.body, nullptr, false);
        const int group = o.is_object() ? o.value("group", 5) : 5;
        std::vector<Experience> eps;
        for (const auto & e : S.experience->all())
            if (e.kind == "episode") eps.push_back(e);
        std::set<long> used;
        json made = json::array();
        auto section = [](const std::string & t, const char * head, const char * next) {
            const size_t a = t.find(head);
            if (a == std::string::npos) return std::string();
            const size_t b = next ? t.find(next, a) : std::string::npos;
            std::string x = t.substr(a + strlen(head), b == std::string::npos ? std::string::npos : b - a - strlen(head));
            while (!x.empty() && isspace((unsigned char) x.back())) x.pop_back();
            while (!x.empty() && isspace((unsigned char) x.front())) x.erase(x.begin());
            return x;
        };
        auto lines = [](const std::string & t) {
            std::vector<std::string> v;
            size_t i = 0;
            while (i < t.size()) {
                size_t j = t.find('\n', i);
                if (j == std::string::npos) j = t.size();
                std::string l = t.substr(i, j - i);
                while (!l.empty() && (l.front() == '-' || l.front() == ' ' || isdigit((unsigned char) l.front()) || l.front() == '.')) l.erase(l.begin());
                if (l.size() > 3) v.push_back(l);
                i = j + 1;
            }
            return v;
        };
        for (const auto & seed : eps) {
            if (used.count(seed.id)) continue;
            std::vector<Experience> g{seed};
            for (const auto & h : S.experience->search(seed.goal + " " + seed.structure + " " + seed.lesson, 4 * group)) {
                Experience e;
                if ((int) g.size() >= group) break;
                if (h.id == seed.id || used.count(h.id) || !S.experience->get(h.id, &e) || e.kind != "episode") continue;
                g.push_back(e);
            }
            if (g.size() < 2) continue;
            std::string body;
            Experience st;
            st.kind = "strategy";
            for (auto e : g) {
                used.insert(e.id);
                st.derived_from.push_back(e.id);
                e.code.clear();
                e.goal = e.goal.substr(0, 500);
                body += ExperienceStore::render(e, 1800) + "\n";
            }
            const std::string prompt =
                "<|im_start|>system\nYou distil reusable problem-solving strategies from records of past attempts.<|im_end|>\n<|im_start|>user\n" + body +
                "These are records of attempts at different tasks (outcome verified = it passed, failed = it did not). Write what a solver of a NEW, "
                "different task of this kind should know. Do not name the tasks or repeat their specifics; state what transfers. Use exactly this form:\n"
                "APPLIES WHEN: <one or two sentences: the kind of problem>\nPRINCIPLES:\n- <up to 5 lines>\nPROCEDURE:\n1. <up to 6 steps>\n"
                "PITFALLS:\n- <up to 5 lines: what failed and why>\nVERIFY: <how to check a result of this kind>\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
            GenParams p;
            p.max_tokens = 700;
            p.temperature = 0;
            const CtxId c = sched.create();
            const GenResult r = sched.generate(c, eng.tokenize(prompt), p).get();
            sched.release(c);
            std::vector<Token> toks = r.tokens;
            if (r.reason == StopReason::Eog && !toks.empty()) toks.pop_back();
            const std::string t = eng.detokenize(toks, false);
            st.goal = section(t, "APPLIES WHEN:", "PRINCIPLES:");
            st.lesson = section(t, "PRINCIPLES:", "PROCEDURE:");
            st.steps_ok = lines(section(t, "PROCEDURE:", "PITFALLS:"));
            st.steps_failed = lines(section(t, "PITFALLS:", "VERIFY:"));
            st.verification = section(t, "VERIFY:", nullptr);
            st.generated_tokens = (long) r.tokens.size();
            if (st.goal.empty() || st.lesson.empty()) { made.push_back({{"episodes", st.derived_from}, {"error", "the reply did not have the form"}}); continue; }
            std::string kinds;
            for (const auto & e : g) kinds += e.structure + "; ";
            st.structure = kinds.substr(0, 300);
            const long id = S.experience->add(st);
            made.push_back({{"id", id}, {"episodes", st.derived_from}, {"tokens", st.generated_tokens}});
        }
        res.set_content(json({{"strategies", made}, {"records", S.experience->size()}}).dump(1), "application/json");
    });
    http.Post("/v1/experience/freeze", [&](const httplib::Request &, httplib::Response & res) {
        if (!S.experience) { bad(res, 404, "no experience store"); return; }
        res.set_content(json({{"digest", S.experience->freeze()}, {"records", S.experience->size()}}).dump(), "application/json");
    });
    http.Get("/v1/experience", [&](const httplib::Request &, httplib::Response & res) {
        if (!S.experience) { bad(res, 404, "no experience store"); return; }
        int ep = 0, stg = 0, ver = 0;
        for (const auto & e : S.experience->all()) { ep += e.kind == "episode"; stg += e.kind == "strategy"; ver += e.outcome == "verified"; }
        res.set_content(json({{"episodes", ep}, {"strategies", stg}, {"verified", ver}, {"frozen", S.experience->frozen()}, {"digest", S.experience->digest()}}).dump(), "application/json");
    });
    // Outcome of a recorded attempt, set from outside by whoever verified it (training tasks only).
    http.Post("/v1/experience/outcome", [&](const httplib::Request & req, httplib::Response & res) {
        if (!S.experience) { bad(res, 404, "no experience store"); return; }
        json o = json::parse(req.body, nullptr, false);
        if (o.is_discarded()) { bad(res, 400, "bad json"); return; }
        const bool ok = S.experience->set_outcome(o.value("source", std::string()), o.value("id", 0L), o.value("outcome", std::string("unverified")));
        res.set_content(json({{"updated", ok}, {"records", S.experience->size()}}).dump(), "application/json");
    });
    http.Get("/v1/stats", [&](const httplib::Request &, httplib::Response & res) {
        const Stats st = sched.stats();
        const GpuMemory g = gpu.read();
        json mem = json::object();
        for (const auto & kv : eng.memory_breakdown()) mem[kv.first] = kv.second;
        int used, n;
        {
            std::lock_guard<std::mutex> lk(S.mu);
            used = S.used;
            n = (int) S.sessions.size();
        }
        res.set_content(json({{"uptime_s", std::chrono::duration<double>(Clock::now() - S.t0).count()}, {"sessions", n}, {"places_used", used},
                              {"places", S.capacity}, {"decode_tokens", st.decode_tokens}, {"prefill_tokens", st.prefill_tokens},
                              {"cached_tokens", st.cached_tokens}, {"forks", st.forks}, {"memory", json::parse(eng.memory_report(), nullptr, false)}, {"busy_s", st.busy_s}, {"steps", st.steps}, {"decode_steps", st.decode_steps}, {"decode_step_s", st.decode_step_s},
                              {"cells_unique", st.cells_unique}, {"kv_free_positions", st.kv_free}, {"kv_total_positions", S.kv_total}, {"mem_waits", st.mem_waits},
                              {"mem_waiting", st.mem_waiting}, {"mem_defers", st.mem_defers}, {"mem_deferred", st.mem_deferred}, {"batch_time_s", st.batch_time_s}, {"snapshot_hits", st.snapshot_hits}, {"live_contexts", st.live_contexts}, {"cells_logical", st.cells_logical}, {"energy_j", S.energy_j.load()},
                              {"gpu_temp_c", g.temperature_c}, {"gpu_power_w", g.power_mw / 1000.0}, {"gpu_util", g.util_percent},
                              {"gpu_mem_used", g.used}, {"gpu_process_used", g.process_used}, {"gpu_peak_process_used", gpu.peak_process_used()},
                              {"gpu_throttle", throttle_reason_names(g.throttle_reasons)}, {"sm_clock_mhz", g.sm_clock_mhz}, {"engine_memory", mem}}).dump(),
                        "application/json");
    });
    http.Get("/v1/models", [&](const httplib::Request &, httplib::Response & res) {
        res.set_content(json({{"object", "list"}, {"data", json::array({{{"id", "housho"}, {"object", "model"}}})}}).dump(), "application/json");
    });
    // Plain chat completion: ChatML rendering of the messages, one context per request. No tools, no streaming.
    http.Post("/v1/chat/completions", [&](const httplib::Request & req, httplib::Response & res) {
        json o = json::parse(req.body, nullptr, false);
        if (o.is_discarded() || !o.contains("messages")) return bad(res, 400, "body must be JSON with messages");
        if (o.value("stream", false)) return bad(res, 400, "streaming is not supported");
        {
            std::unique_lock<std::mutex> lk(S.mu);
            S.cv.wait(lk, [&] { return S.used + 1 <= S.capacity; });
            S.used++;
        }
        const bool think = o.value("reasoning_effort", std::string("none")) != "none";
        const json tools = o.value("tools", json::array());
        std::string prompt = chatml(o["messages"], tools) + (think ? "<|im_start|>assistant\n<think>\n" : "<|im_start|>assistant\n<think>\n\n</think>\n\n");
        GenParams p;
        p.max_tokens = o.contains("max_completion_tokens") ? o["max_completion_tokens"].get<int>() : o.value("max_tokens", 4096);
        p.temperature = o.value("temperature", 0.0f);
        p.top_p = o.value("top_p", 1.0f);
        p.seed = o.value("seed", (uint64_t) 0);
        std::vector<Token> toks = eng.tokenize(prompt);
        json out;
        if ((int) toks.size() + 16 > eng.n_ctx_seq()) {
            bad(res, 400, "context_length_exceeded: the prompt has " + std::to_string(toks.size()) + " tokens, the limit is " + std::to_string(eng.n_ctx_seq()));
        } else {
            p.max_tokens = std::max(1, std::min(p.max_tokens, eng.n_ctx_seq() - (int) toks.size() - 8));
            const CtxId c = sched.create();
            const GenResult r = sched.generate(c, toks, p).get();
            sched.release(c);
            std::string text = eng.detokenize(r.tokens, false);
            std::string reasoning;
            const size_t te = text.find("</think>");
            if (think && te != std::string::npos) {
                reasoning = text.substr(0, te);
                text = text.substr(te + 8);
                while (!text.empty() && text[0] == '\n') text.erase(0, 1);
            }
            if (r.reason == StopReason::Error) {
                bad(res, 500, r.error);
            } else {
                long call_seq = S.seq.fetch_add(16);
                std::string rest;
                const json calls = tools.empty() ? json::array() : parse_tool_calls(text, tools, &rest, &call_seq);
                json msg = {{"role", "assistant"}, {"content", json::parse(clean(calls.empty() ? text : rest))}};
                if (!calls.empty()) msg["tool_calls"] = calls;
                if (!reasoning.empty()) msg["reasoning_content"] = json::parse(clean(reasoning));
                out = {{"id", "chatcmpl-" + std::to_string(S.seq.fetch_add(1))}, {"object", "chat.completion"}, {"model", o.value("model", std::string("housho"))},
                       {"choices", json::array({{{"index", 0}, {"message", msg}, {"finish_reason", !calls.empty() ? "tool_calls" : r.reason == StopReason::MaxTokens ? "length" : "stop"}}})},
                       {"usage", {{"prompt_tokens", r.n_prompt}, {"completion_tokens", r.tokens.size()}, {"total_tokens", r.n_prompt + (int) r.tokens.size()},
                                  {"prompt_tokens_details", {{"cached_tokens", r.n_prompt_cached}}}}}};
                res.set_content(out.dump(), "application/json");
            }
        }
        std::lock_guard<std::mutex> lk(S.mu);
        S.used--;
        S.cv.notify_all();
    });

    std::fprintf(stderr, "housho-serve: %d sequences x %d tokens, %d places for sessions, listening on %s:%d\n", seqs, ctx_per_seq, S.capacity, host.c_str(), port);
    http.listen(host, port);
    S.stop = true;
    S.cv.notify_all();
    energy.join();
    return 0;
}
