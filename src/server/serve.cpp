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
//   GET    /v1/ledger[?task_id=..]      the ledger records of all sessions since the server started (also forgotten ones)
//   GET    /v1/ledger/<id>              one session's record
//   POST   /v1/chat/completions         OpenAI-compatible text completion for third-party harnesses (baseline)
//
// Every session has its own Runtime, its own persistent memory directory and its own contexts; all of them decode
// through the one Scheduler, so their tokens share batches. Nothing of a session runs on this host: file tools and
// commands are executed by the harness in the task's environment. Sessions beyond the sequence capacity wait in
// a queue (admission control) instead of failing.
//
// Ledger. What every session cost is counted here, not by the harness: per session (with the task_id, trial_id and
// condition the harness gave when it opened the session), per agent of the session (lead, branch, worker) and per
// kind of context (conversation, probe, fork plan). The record is written to <data>/ledger/<session>.json every
// --ledger-period seconds (default 2) by replacing the file, once more when the session ends, and for every
// unfinished session when the server receives SIGTERM or SIGINT. A harness that times out, is killed, or never
// asks for the result therefore loses nothing; if the server itself is killed (SIGKILL, crash), the last periodic
// record is what remains, at most one period old. A value that is not known is null in the record, never 0.
#include "housho/memory_loop.h"
#include "housho/chat_format.h"
#include "housho/agent.h"
#include "housho/engine.h"
#include "housho/default_model.h"
#include "housho/multi_user_memory.h"
#include "housho/native/gguf.h"
#include "housho/sleep.h"
#include "housho/telemetry.h"

#include <httplib.h>
#include <set>
#include <nlohmann/json.hpp>

#include <atomic>
#include <cmath>
#include <csignal>
#include <fcntl.h>
#include <poll.h>
#include <unistd.h>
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
static json btf_evals_json(const housho::AgentResult & r);
static json btf_branches_json(const housho::AgentResult & r);

namespace {

struct ExecReq {
    int id;
    std::string command;
    int timeout_s;
    std::string op;                                                // "": a command for the environment; else a sandbox operation
    int sandbox = 0;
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
    std::mutex events_mu;                                          // events only (agent threads append; never held together with mu by them)
    json events = json::array();                                  // stalls, progress, compactions (RuntimeConfig::on_event); not part of the trace
    double exec_s = 0;
    long exec_calls = 0;
    Clock::time_point t_created = Clock::now(), t_start = Clock::now(), t_end = Clock::now();
    double energy_j0 = 0, energy_j1 = 0;
    Stats st0, st1;
    int64_t created_ms = 0, started_ms = 0, ended_ms = 0;        // wall clock (unix, ms); 0: has not happened
    std::atomic<int64_t> last_poll_ms{0};                        // the harness last asked for work then
    long ledger_seq = 0;
};

std::atomic<int> g_signal{0};
void on_signal(int sig) { g_signal.store(sig); }

int64_t unix_ms() { return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count(); }

struct Server {
    Engine * eng = nullptr;
    Scheduler * sched = nullptr;
    GpuMonitor * gpu = nullptr;
    std::string data_dir;
    ExperienceStore * experience = nullptr;
    BrainVault * brain = nullptr;
    MultiUserMemory * multi_user = nullptr;
    EpisodicLog * episodic = nullptr;
    SkillStore * skills = nullptr;
    SleepController * sleep = nullptr;
    bool brain_inject = false, brain_tools = false, brain_reflect = false, brain_principles = false;
    bool brain_meditate = false, brain_ruminate = false, brain_dream = false, brain_chat_inject = false;
    bool history_tools = false, sleep_mode = false, brain_reflect_async = false;
    bool require_user_id = false, hide_memory_ui = false;
    std::map<std::string, std::string> user_tokens; // optional HOUSHO_USER_TOKENS_FILE: user_id -> bearer token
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
    std::mutex ledger_mu;
    std::map<std::string, json> ledgers;    // last record of every session, kept after the session is forgotten
    std::vector<std::string> ledger_order;
};

std::string cut_utf8(const std::string & s, size_t n) {
    if (s.size() <= n) return s;
    size_t e = n;
    while (e > 0 && ((unsigned char) s[e] & 0xC0) == 0x80) e--;
    return s.substr(0, e);
}

// Text that may hold arbitrary bytes (command output) as valid UTF-8 for JSON.
std::string clean(const std::string & s) { return json(s).dump(-1, ' ', false, json::error_handler_t::replace); }

// HOUSHO_TRACE=<file|fifo> (off by default): one JSON line per event, for experiments.
// Recording never holds up inference: a request only queues its line; one writer thread writes it without blocking
// and drops it (and counts the drop) when nobody reads, the reader stalls, or the queue is full.
static std::atomic<uint64_t> g_trace_dropped{0};              // also in /v1/stats: a signal exit runs no destructor

class TraceWriter {
public:
    explicit TraceWriter(std::string path) : path_(std::move(path)), thread_([this] { run(); }) {}
    ~TraceWriter() {
        { std::lock_guard<std::mutex> lk(mu_); stop_ = true; }
        cv_.notify_all();
        thread_.join();
    }
    void push(std::string line) {
        std::lock_guard<std::mutex> lk(mu_);
        if (bytes_ + line.size() > kMaxQueued) { drop(); return; }
        bytes_ += line.size();
        queue_.push_back(std::move(line));
        cv_.notify_one();
    }

private:
    static constexpr size_t kMaxQueued = 32u << 20;
    static constexpr int kWriteMs = 200;                          // per line, and only the writer thread waits

    void drop() {                                                 // 1st, 2nd, 4th, 8th ... so that a stall cannot flood the log
        const uint64_t n = ++dropped_;
        ++g_trace_dropped;
        if ((n & (n - 1)) == 0) std::fprintf(stderr, "[trace] dropped %llu line(s)\n", (unsigned long long) n);
    }
    bool write_line(const std::string & line) {
        const int fd = ::open(path_.c_str(), O_WRONLY | O_APPEND | O_CREAT | O_NONBLOCK | O_CLOEXEC, 0600);
        if (fd < 0) return false;                                 // a FIFO without a reader: ENXIO
        const std::string out = torn_ ? "\n" + line : line;       // close off a line that was cut short
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(kWriteMs);
        size_t off = 0;
        while (off < out.size()) {
            const ssize_t w = ::write(fd, out.data() + off, out.size() - off);
            if (w > 0) { off += (size_t) w; continue; }
            if (w < 0 && errno != EAGAIN && errno != EINTR) break;
            const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now()).count();
            if (left <= 0) break;
            pollfd p{fd, POLLOUT, 0};
            ::poll(&p, 1, (int) left);
        }
        ::close(fd);
        torn_ = off < out.size() && (off > 0 || torn_);
        return off == out.size();
    }
    void run() {
        sigset_t pipe; sigemptyset(&pipe); sigaddset(&pipe, SIGPIPE);
        pthread_sigmask(SIG_BLOCK, &pipe, nullptr);               // a reader that leaves gives EPIPE, not a signal
        std::unique_lock<std::mutex> lk(mu_);
        for (;;) {
            cv_.wait(lk, [this] { return stop_ || !queue_.empty(); });
            if (queue_.empty()) return;
            std::string line = std::move(queue_.front());
            queue_.pop_front();
            bytes_ -= line.size();
            const bool stopping = stop_;
            lk.unlock();
            const bool ok = write_line(line);
            lk.lock();
            if (!ok) drop();
            if (!ok && stopping) { dropped_ += queue_.size(); g_trace_dropped += queue_.size(); break; }  // do not delay shutdown for a dead reader
        }
        if (dropped_) std::fprintf(stderr, "[trace] dropped %llu line(s) in total\n", (unsigned long long) dropped_);
    }

    std::string path_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::string> queue_;
    size_t bytes_ = 0;
    uint64_t dropped_ = 0;
    bool stop_ = false, torn_ = false;
    std::thread thread_;                                          // last: it uses everything above
};

static void housho_trace(json j) {
    static const char * path = std::getenv("HOUSHO_TRACE");
    if (!path) return;
    static TraceWriter writer(path);
    j["t_ms"] = (long long) std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
    for (auto & v : j)                                            // scrub the values, not the JSON text: its escapes must survive
        if (v.is_string()) v = EpisodicLog::scrub_secrets(v.get<std::string>());
    writer.push(j.dump(-1, ' ', false, json::error_handler_t::replace) + "\n");
}
#include "serve_chat.inc"
#include "live_ui.inc"
#include "memory_ui.inc"

struct SleepUserGuard {
    SleepController * sc = nullptr;
    explicit SleepUserGuard(SleepController * s) : sc(s) { if (sc) sc->on_user_request_start(); }
    ~SleepUserGuard() { if (sc) sc->on_user_request_end(); }
};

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
        {"budget_grows", r.budget_grows}, {"stalls", r.stalls}, {"stall_appends", r.stall_appends}, {"pages_used", r.pages_used}, {"pages_unused", r.pages_unused},
        {"files_kept", r.files_kept}, {"avoided_read_chars", r.avoided_read_chars}, {"page_build_s", r.page_build_s}, {"rebuild_s", r.rebuild_s},
        {"btf_forks", r.btf_forks}, {"btf_skipped_no_budget", r.btf_skipped_no_budget}, {"btf_skipped_no_plan", r.btf_skipped_no_plan}, {"btf_branches", r.btf_branches},
        {"btf_rungs", r.btf_rungs}, {"btf_eliminated", r.btf_eliminated}, {"btf_adopt_solved", r.btf_adopt_solved}, {"btf_adopt_partial", r.btf_adopt_partial},
        {"btf_findings_only", r.btf_findings_only}, {"btf_generated", r.btf_generated}, {"btf_plan_tokens", r.btf_plan_tokens}, {"btf_report_tokens", r.btf_report_tokens},
        {"btf_cap", r.btf_cap}, {"btf_prompt_evaluated", r.btf_prompt_evaluated}, {"btf_inherited", r.btf_inherited}, {"btf_s", r.btf_s},
        {"btf_evals", btf_evals_json(r)}, {"btf_branch_log", btf_branches_json(r)},
        {"btf_skipped_live_state", r.btf_skipped_live_state}, {"btf_skipped_no_room", r.btf_skipped_no_room}, {"btf_skipped_no_isolation", r.btf_skipped_no_isolation}, {"btf_hard_stops", r.btf_hard_stops},
        {"btf_isolated_branches", r.btf_isolated_branches}, {"fork_skipped_live_state", r.fork_skipped_live_state}, {"fork_skipped_no_isolation", r.fork_skipped_no_isolation},
        {"btf_eval_generated", r.btf_eval_generated}, {"btf_eval_prefill", r.btf_eval_prefill}, {"btf_eval_s", r.btf_eval_s}, {"btf_eval_checkpoints", r.btf_eval_checkpoints}, {"btf_eval_changed", r.btf_eval_changed}, {"btf_plan_prefill", r.btf_plan_prefill}, {"btf_knowledge_facts", r.btf_knowledge_facts}, {"btf_knowledge_refuted", r.btf_knowledge_refuted},
        {"thought_forks", r.thought_forks}, {"branches", r.branches}, {"branches_stopped", r.branches_stopped}, {"branches_pruned", r.branches_pruned}, {"exp_shown", s.exp_shown}, {"exp_store", s.exp_digest}, {"exp_reads", r.exp_reads}, {"exp_searches", r.exp_searches}, {"exp_written", s.exp_written},
        {"brain_searches", r.brain_searches}, {"brain_writes", r.brain_writes}, {"brain_deletes", r.brain_deletes}, {"brain_reads", r.brain_reads}, {"brain_reflected", r.brain_reflected}, {"brain_reflect_tokens", r.brain_reflect_tokens},
        {"lesson_tokens", r.lesson_tokens}, {"think_closes", r.think_closes}, {"think_long_turns", r.think_long_turns}, {"think_raises", r.think_raises}, {"probes", r.probes}, {"probes_unreadable", r.probes_unreadable}, {"probe_closes_ready", r.probe_closes_ready}, {"probe_closes_regress", r.probe_closes_regress}, {"probe_closes_stale", r.probe_closes_stale}, {"probe_kept", r.probe_kept}, {"probe_tokens", r.probe_tokens}, {"probe_continues", r.probe_continues}, {"probe_raises", r.probe_raises}, {"probe_skipped", r.probe_skipped}, {"probe_fork_s", r.probe_fork_s}, {"probe_gen_s", r.probe_gen_s}, {"probe_prompt_tokens", r.probe_prompt_tokens}, {"think_tier_turns", std::vector<int>(r.think_tier_turns, r.think_tier_turns + 5)}, {"air_hints", r.air_hints}, {"air_long", r.air_long}, {"air_forks", r.air_forks}, {"air_fork_no_room", r.air_fork_no_room}, {"think_checkpoints", r.think_checkpoints}, {"think_extends", r.think_extends}, {"think_loops", r.think_loops},
        {"answer_extends", r.answer_extends}, {"errors", [&] { json a = json::array(); for (const auto & e : r.errors) a.push_back(json::parse(clean(e))); return a; }()}, {"branch_plans", r.branch_plans}, {"branch_state_adopted", r.branch_state_adopted},
        {"branch_prompt", r.branch_prompt}, {"pf_initial", r.pf_initial}, {"pf_tool", r.pf_tool}, {"pf_mem", r.pf_mem}, {"pf_strip", r.pf_strip}, {"pf_fork", r.pf_fork}, {"pf_other", r.pf_other},
        {"visible_tokens", r.visible_tokens}, {"call_tokens", r.call_tokens}, {"compact_reused", r.compact_reused}, {"think_stripped", r.think_stripped}, {"think_strips", r.think_strips}, {"compact_evaluated", r.compact_evaluated}, {"compact_evaluated_stall", r.compact_evaluated_stall}, {"compactions_stall", r.compactions_stall}, {"reread_chars", r.reread_chars}, {"think_tokens", r.think_tokens}, {"branches_restarted", r.branches_restarted}, {"branch_generated", r.branch_generated},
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

// ---- ledger -----------------------------------------------------------------------------------------------------

json account_json(const Account & a, size_t page_bytes, size_t state_bytes) {
    auto t = [](int64_t v) { return v ? json(v) : json(nullptr); };
    return {{"generated_tokens", a.decode_tokens.load()}, {"prefill_tokens", a.prefill_tokens.load()}, {"snapshot_cached_tokens", a.cached_tokens.load()},
            {"forks", a.forks.load()}, {"fork_inherited_tokens", a.fork_inherited_tokens.load()}, {"steps", a.steps.load()}, {"rows", a.rows.load()},
            {"gpu_step_s", a.gpu_step_ns.load() / 1e9}, {"gpu_row_share_s", a.gpu_row_share_ns.load() / 1e9},
            {"mem_waits", a.mem_waits.load()}, {"mem_defers", a.mem_defers.load()},
            {"kv_evictions", a.kv_evictions.load()}, {"kv_restores", a.kv_restores.load()},
            {"kv_pages_to_host", a.kv_pages_to_host.load()}, {"kv_pages_to_gpu", a.kv_pages_to_gpu.load()},
            {"kv_bytes_to_host", a.kv_pages_to_host.load() * page_bytes}, {"kv_bytes_to_gpu", a.kv_pages_to_gpu.load() * page_bytes},
            {"state_evictions", a.state_evictions.load()}, {"state_reloads", a.state_reloads.load()},
            {"state_bytes_to_host", a.state_evictions.load() * state_bytes}, {"state_bytes_to_gpu", a.state_reloads.load() * state_bytes},
            {"first_step_unix_ms", t(a.first_step_unix_ms.load())}, {"last_step_unix_ms", t(a.last_step_unix_ms.load())}};
}

struct AcctSum {
    uint64_t gen = 0, pre = 0, cached = 0, forks = 0, inherited = 0, steps = 0, rows = 0, waits = 0, defers = 0;
    uint64_t kv_ev = 0, kv_re = 0, kv_out = 0, kv_in = 0, st_ev = 0, st_re = 0;
    double row_share_s = 0;
    void add(const Account & a) {
        gen += a.decode_tokens.load(); pre += a.prefill_tokens.load(); cached += a.cached_tokens.load(); forks += a.forks.load();
        inherited += a.fork_inherited_tokens.load(); steps += a.steps.load(); rows += a.rows.load(); waits += a.mem_waits.load(); defers += a.mem_defers.load();
        kv_ev += a.kv_evictions.load(); kv_re += a.kv_restores.load(); kv_out += a.kv_pages_to_host.load(); kv_in += a.kv_pages_to_gpu.load();
        st_ev += a.state_evictions.load(); st_re += a.state_reloads.load(); row_share_s += a.gpu_row_share_ns.load() / 1e9;
    }
};

double r1(double v) { return std::round(v * 10) / 10; }

// The session's record. s.mu is held by the caller. `end`: why the server is writing it for the last time without
// the session having ended ("" otherwise).
json build_ledger(Server & S, Session & s, const std::string & end) {
    size_t page_bytes = 0, state_bytes = 0;
    S.eng->tier_unit_bytes(&page_bytes, &state_bytes);
    auto opt = [&](const char * k) { return s.options.contains(k) && s.options[k].is_string() ? json(s.options[k]) : json(nullptr); };
    auto tm = [](int64_t v) { return v ? json(v) : json(nullptr); };
    const bool done = s.state == "done";
    const int64_t now = unix_ms();
    json j = {{"schema", "housho-ledger-1"}, {"session_id", s.id}, {"task_id", opt("task_id")}, {"trial_id", opt("trial_id")}, {"condition", opt("condition")},
              {"state", s.state}, {"status", done ? json(s.result.status) : json(nullptr)}, {"final", done},
              {"server_end", end.empty() ? json(nullptr) : json(end)}, {"seq", ++s.ledger_seq}, {"written_unix_ms", now},
              {"created_unix_ms", tm(s.created_ms)}, {"started_unix_ms", tm(s.started_ms)}, {"ended_unix_ms", tm(s.ended_ms)},
              {"queue_s", s.started_ms ? json((s.started_ms - s.created_ms) / 1e3) : json(nullptr)},
              {"wall_s", s.started_ms ? json(((done && s.ended_ms ? s.ended_ms : now) - s.started_ms) / 1e3) : json(nullptr)},
              {"exec_s", s.exec_s}, {"exec_calls", s.exec_calls}, {"harness_last_poll_unix_ms", tm(s.last_poll_ms.load())}};
    if (!s.rt) {                                                 // never started: nothing was counted, and nothing is claimed
        for (const char * k : {"generated", "prefill", "thought_fork", "probe", "kv", "gpu", "counters_through", "branches"}) j[k] = nullptr;
        return j;
    }
    AcctSum all, probe, plan, branch;
    double think = 0, think_disc = 0, answer = 0, toolcall = 0, discard = 0, lesson = 0;
    double pf_init = 0, pf_tool = 0, pf_mem = 0, pf_strip = 0, pf_fork = 0, pf_other = 0, compact = 0, compact_reused = 0;
    long probes = 0, turns = 0, tool_calls = 0, n_branches = 0, unknown = 0, compactions = 0;
    json branches = json::array();
    const auto entries = s.rt->ledger();
    for (const auto & e : entries) {
        AgentResult c;
        bool has, ended;
        double t_end;
        {
            std::lock_guard<std::mutex> lk(e->mu);
            c = e->counters;
            has = e->has_counters;
            ended = e->ended;
            t_end = e->t_end;
        }
        const bool is_branch = e->role == "branch";
        all.add(*e->main); all.add(*e->probe); all.add(*e->fork_plan);
        probe.add(*e->probe);
        plan.add(*e->fork_plan);
        if (is_branch) { branch.add(*e->main); branch.add(*e->probe); n_branches++; }
        json b = {{"branch_id", "a" + std::to_string(e->id)}, {"parent", e->parent ? json("a" + std::to_string(e->parent)) : json(nullptr)}, {"role", e->role},
                  {"task", e->task >= 0 ? json(e->task) : json(nullptr)}, {"ended", ended}, {"t_start_s", e->t_start}, {"t_end_s", t_end >= 0 ? json(t_end) : json(nullptr)},
                  {"scheduler", {{"conversation", account_json(*e->main, page_bytes, state_bytes)}, {"probe", account_json(*e->probe, page_bytes, state_bytes)},
                                 {"fork_plan", account_json(*e->fork_plan, page_bytes, state_bytes)}}}};
        if (!has) {
            unknown++;
            b["counters"] = nullptr;                             // the agent has not finished a turn: its own counters are not known yet
        } else {
            const double tc = c.tok_code + c.tok_tool + c.tok_coord + c.tok_mem;
            think += c.think_tokens; think_disc += c.think_discarded; answer += c.tok_answer; toolcall += tc; discard += c.tok_discard; lesson += c.lesson_tokens;
            const double own_fork = c.pf_fork - c.fold_pf_fork;
            if (is_branch) pf_fork += own_fork + c.pf_initial; else { pf_init += c.pf_initial; pf_fork += own_fork; }
            pf_tool += c.pf_tool - c.fold_pf_tool; pf_mem += c.pf_mem - c.fold_pf_mem; pf_strip += c.pf_strip - c.fold_pf_strip; pf_other += c.pf_other - c.fold_pf_other;
            compact += c.compact_evaluated - c.fold_compact_evaluated; compact_reused += c.compact_reused - c.fold_compact_reused;
            probes += c.probes; turns += c.turns; tool_calls += c.tool_calls; compactions += c.compactions;
            b["counters"] = {{"status", ended ? json(c.status) : json(nullptr)}, {"turns", c.turns}, {"tool_calls", c.tool_calls}, {"generated_tokens", c.generated_tokens},
                             {"thinking_tokens", c.think_tokens}, {"thinking_tokens_discarded", c.think_discarded}, {"answer_tokens", r1(c.tok_answer)},
                             {"tool_call_tokens", r1(tc)}, {"tool_call_code_tokens", r1(c.tok_code)}, {"discarded_tokens", r1(c.tok_discard)},
                             {"prompt_tokens", c.prompt_tokens}, {"prompt_cached_tokens", c.cached_tokens},
                             {"pf_initial", c.pf_initial}, {"pf_tool", c.pf_tool - c.fold_pf_tool}, {"pf_mem", c.pf_mem - c.fold_pf_mem}, {"pf_strip", c.pf_strip - c.fold_pf_strip},
                             {"pf_fork", own_fork}, {"pf_other", c.pf_other - c.fold_pf_other}, {"compact_evaluated", c.compact_evaluated - c.fold_compact_evaluated},
                             {"compact_reused", c.compact_reused - c.fold_compact_reused}, {"compactions", c.compactions}, {"think_strips", c.think_strips},
                             {"probes", c.probes}, {"probe_tokens", c.probe_tokens}, {"probe_prompt_tokens", c.probe_prompt_tokens}, {"probe_fork_s", c.probe_fork_s},
                             {"probe_gen_s", c.probe_gen_s}, {"thought_forks", c.thought_forks}, {"branches", c.branches}, {"cutoffs", c.cutoffs},
                             {"lesson_tokens", c.lesson_tokens}, {"llm_s", c.llm_s}, {"think_closes", c.think_closes},
                             // from the parsed stream of every turn (chat format): text for the user and tool calls; with a format
                             // without a think block (Muse Glimmer) thinking_tokens is the parsed reasoning and the three are exact
                             {"visible_tokens_parsed", c.visible_tokens}, {"tool_call_tokens_parsed", c.call_tokens}};
        }
        branches.push_back(b);
    }
    // Generated tokens. `total` is what the scheduler counted, token by token. The classes are the agents' own
    // counts as of their last finished turn (thinking: exact; answer and tool call: a turn's remaining tokens
    // divided by characters); `unclassified` is the rest: turns in progress, and rounding.
    const double classified = (think - think_disc) + answer + toolcall + discard + (double) probe.gen + (double) plan.gen + lesson;
    j["generated"] = {{"total", all.gen}, {"thinking", think}, {"thinking_in_discarded_turns", think_disc}, {"answer", r1(answer)}, {"tool_call", r1(toolcall)},
                      {"discarded", r1(discard)}, {"probe", probe.gen}, {"fork_plan", plan.gen}, {"lesson", lesson}, {"unclassified", r1((double) all.gen - classified)}};
    // Prompt tokens evaluated. New: initial (system prompt and task) and new_information (tool output, memory
    // lookups). Recomputed: what the model had seen before and evaluated again after a change of the context.
    const double pclass = pf_init + pf_tool + pf_mem + compact + pf_strip + pf_fork + pf_other + (double) probe.pre + (double) plan.pre;
    j["prefill"] = {{"total", all.pre}, {"initial", pf_init}, {"new_information", {{"tool_output", pf_tool}, {"memory_lookup", pf_mem}}},
                    {"recomputed", {{"compaction_rebuild", compact}, {"thinking_strip", pf_strip}, {"fork", pf_fork}}}, {"other", pf_other},
                    {"probe", probe.pre}, {"fork_plan", plan.pre}, {"unclassified", (double) all.pre - pclass},
                    {"not_evaluated", {{"snapshot_cached", all.cached}, {"compaction_reused", compact_reused}, {"fork_inherited", all.inherited}}}};
    j["thought_fork"] = {{"branches", n_branches}, {"generated_tokens", branch.gen + plan.gen}, {"prefill_tokens", branch.pre + plan.pre},
                         {"plan_generated_tokens", plan.gen}, {"fork_inherited_tokens", branch.inherited + plan.inherited},
                         {"gpu_row_share_s", branch.row_share_s + plan.row_share_s}};
    j["probe"] = {{"contexts", probe.forks}, {"generated_tokens", probe.gen}, {"prefill_tokens", probe.pre}, {"fork_inherited_tokens", probe.inherited},
                  {"gpu_row_share_s", probe.row_share_s}, {"probes_counted_by_agents", probes}};
    j["kv"] = {{"evictions", all.kv_ev}, {"restores", all.kv_re}, {"pages_to_host", all.kv_out}, {"pages_to_gpu", all.kv_in},
               {"bytes_to_host", all.kv_out * page_bytes}, {"bytes_to_gpu", all.kv_in * page_bytes}, {"state_evictions", all.st_ev}, {"state_reloads", all.st_re},
               {"state_bytes_to_host", all.st_ev * state_bytes}, {"state_bytes_to_gpu", all.st_re * state_bytes}, {"mem_waits", all.waits}, {"mem_defers", all.defers},
               {"tiered", S.eng->kv_tiered()}};
    const Account & sa = *s.rt->session_account();
    // gpu_step_s: time of the forward passes in which the session had at least one row, each pass once (measured;
    // sessions that share a pass each count it). gpu_row_share_s: passes divided among their owners by rows (an
    // attribution; over all sessions it adds up to the busy time).
    j["gpu"] = {{"gpu_step_s", sa.gpu_step_ns.load() / 1e9}, {"steps", sa.steps.load()}, {"gpu_row_share_s", all.row_share_s}, {"rows", all.rows},
                {"first_step_unix_ms", tm(sa.first_step_unix_ms.load())}, {"last_step_unix_ms", tm(sa.last_step_unix_ms.load())}};
    j["counters_through"] = {{"agents", entries.size()}, {"agents_without_counters", unknown}, {"turns", turns}, {"tool_calls", tool_calls}, {"compactions", compactions}};
    j["branches"] = branches;
    return j;
}

void write_file_atomic(const std::string & path, const std::string & text, bool sync) {
    const std::string tmp = path + ".tmp";
    const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return;
    size_t off = 0;
    while (off < text.size()) {
        const ssize_t n = ::write(fd, text.data() + off, text.size() - off);
        if (n <= 0) break;
        off += (size_t) n;
    }
    if (sync) ::fsync(fd);
    ::close(fd);
    if (off == text.size()) ::rename(tmp.c_str(), path.c_str());
}

// s.mu is held by the caller.
void persist_ledger(Server & S, Session & s, const std::string & end, bool sync) {
    json j;
    try {
        j = build_ledger(S, s, end);
    } catch (const std::exception & e) {
        std::fprintf(stderr, "housho-serve: ledger of %s: %s\n", s.id.c_str(), e.what());
        return;
    }
    write_file_atomic(S.data_dir + "/ledger/" + s.id + ".json", j.dump(1), sync);
    std::lock_guard<std::mutex> lk(S.ledger_mu);
    if (!S.ledgers.count(s.id)) S.ledger_order.push_back(s.id);
    S.ledgers[s.id] = std::move(j);
}

void run_session(Server & S, std::shared_ptr<Session> sp) {
    Session & s = *sp;
    {   // admission: wait for room
        std::unique_lock<std::mutex> lk(S.mu);
        // room in sequence places, and in the KV pool: a new task waits while less than a tenth of the pool is free
        // or contexts are already set aside for memory (unless nothing else is running)
        for (;;) {
            if (s.cancelled || S.stop) break;
            while (S.used + s.places > S.capacity && chat_evict_idle(S)) {}     // idle chat sessions give their places up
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
            s.ended_ms = unix_ms();
            persist_ledger(S, s, "", true);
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
    // one relay for commands and for sandbox operations (branch_isolation: the harness provides branch sandboxes)
    auto relay = [&S, &s](const std::string & op, int sandbox, const std::string & command, int timeout_s) -> std::pair<int, std::string> {
        const auto t0 = Clock::now();
        std::unique_lock<std::mutex> lk(s.mu);
        if (s.cancelled) return {-1, "session cancelled"};
        const int id = s.next_call++;
        ExecReq rq{id, command, timeout_s};
        rq.op = op; rq.sandbox = sandbox;
        s.out.push_back(rq);
        s.answers[id] = {false, {-1, ""}};
        s.cv.notify_all();
        // the harness enforces the command's timeout; this wait only covers a harness that went away
        const bool got = s.cv.wait_for(lk, std::chrono::seconds(timeout_s + 300), [&] { return s.answers[id].first || s.cancelled; });
        std::pair<int, std::string> r = got && !s.cancelled ? s.answers[id].second : std::make_pair(-1, std::string("no answer from the harness"));
        s.answers.erase(id);
        const double dt = std::chrono::duration<double>(Clock::now() - t0).count();
        s.exec_s += dt;
        s.exec_calls++;
        json tr = {{"t", std::chrono::duration<double>(t0 - s.t_start).count()}, {"dur_s", dt}, {"command", json::parse(clean(cut_utf8(command, 4000)))},
                   {"exit_code", r.first}, {"output_bytes", r.second.size()}, {"output_head", json::parse(clean(cut_utf8(r.second, 2000)))}};
        if (sandbox > 0) tr["sandbox"] = sandbox;
        if (!op.empty() && op != "exec") tr["op"] = op;
        s.trace.push_back(tr);
        return r;
    };
    rc.remote_exec = [relay](const std::string & command, int timeout_s) { return relay("", 0, command, timeout_s); };
    if (o.value("branch_isolation", false)) rc.remote_sandbox = relay;
    rc.artifact_dir = S.data_dir + "/btf/" + s.id;
    // One line per finished turn, appended at once: <data>/ledger/<session>.turns.jsonl (what was generated when,
    // whatever happens to the session afterwards).
    const std::string turns_path = S.data_dir + "/ledger/" + s.id + ".turns.jsonl";
    auto turns_mu = std::make_shared<std::mutex>();
    rc.on_turn = [&s, turns_path, turns_mu](AgentId agent, int turn, long gen, long think, long prompt, long cached, const char * stop) {
        char line[320];
        const int n = snprintf(line, sizeof line, "{\"unix_ms\":%lld,\"t_s\":%.3f,\"branch_id\":\"a%d\",\"turn\":%d,\"generated\":%ld,\"thinking\":%ld,\"prompt\":%ld,\"prompt_cached\":%ld,\"stop\":\"%s\"}\n",
                               (long long) unix_ms(), std::chrono::duration<double>(Clock::now() - s.t_start).count(), (int) agent, turn, gen, think, prompt, cached, stop);
        std::lock_guard<std::mutex> lk(*turns_mu);
        const int fd = ::open(turns_path.c_str(), O_WRONLY | O_CREAT | O_APPEND, 0644);
        if (fd < 0) return;
        if (::write(fd, line, (size_t) std::min<int>(n, (int) sizeof line - 1)) < 0) {}
        ::close(fd);
    };
    // Measurement only, the same way: stalls, progress and compactions, <data>/ledger/<session>.events.jsonl and
    // "events" of session.json. Kept apart from "trace", whose entries are commands (t, dur_s, command).
    const std::string events_path = S.data_dir + "/ledger/" + s.id + ".events.jsonl";
    rc.on_event = [&s, events_path](AgentId agent, int turn, const char * event, const std::string & members) {
        char head[200];
        snprintf(head, sizeof head, "{\"unix_ms\":%lld,\"t\":%.3f,\"agent\":%d,\"turn\":%d,\"event\":\"%s\"",
                 (long long) unix_ms(), std::chrono::duration<double>(Clock::now() - s.t_start).count(), (int) agent, turn, event);
        const std::string line = std::string(head) + (members.empty() ? "" : ",") + members + "}\n";
        std::lock_guard<std::mutex> lk(s.events_mu);
        json j = json::parse(line, nullptr, false);
        if (!j.is_discarded()) s.events.push_back(std::move(j));
        const int fd = ::open(events_path.c_str(), O_WRONLY | O_CREAT | O_APPEND, 0644);
        if (fd < 0) return;
        if (::write(fd, line.data(), line.size()) < 0) {}
        ::close(fd);
    };
    AgentConfig ac;
    const int agents = o.value("agents", 1);             // 1: single agent; N > 1: up to N-1 workers; 0: the runtime decides
    ac.can_spawn = agents != 1;
    ac.max_workers = agents > 1 ? agents - 1 : 0;
    // Context budget: the session's value, else the model family's default (housho/default_model.h: the old model
    // 12,000 as before; Muse Glimmer 48,000 when a sequence has 65,536 positions or more).
    ac.context_budget = o.value("context_budget", default_context_budget(S.eng->chat().family(), S.eng->n_ctx_seq()));
    ac.keep_recent = o.value("keep_recent", ac.context_budget > 0 ? ac.context_budget / 4 : 3000);
    ac.context_budget_max = o.value("context_budget_max", 0);
    ac.file_pages = o.value("file_pages", false);
    ac.working_memory = o.value("working_memory", false);
    ac.file_prefetch = o.value("file_prefetch", false);
    ac.stall_turns = o.value("stall_turns", 0);
    ac.stall_append = o.value("stall_append", false);
    ac.thought_branches = o.value("thought_branches", 0);
    ac.branch_share_state = o.value("branch_share_state", true);
    ac.verifier_search = o.value("verifier_search", false);
    ac.btf = o.value("btf", false);
    ac.btf_branches = o.value("btf_branches", 3);
    ac.btf_share = o.value("btf_share", 0.2);
    ac.btf_task_tokens = o.value("btf_task_tokens", 0L);
    ac.btf_rung_tokens = o.value("btf_rung_tokens", 3000L);
    ac.btf_think_budget = o.value("btf_think_budget", 0);
    ac.btf_report_max = o.value("btf_report_max", 1200);
    ac.btf_report_reserve = o.value("btf_report_reserve", 400);
    ac.btf_eval = o.value("btf_eval", std::string("rule"));
    ac.btf_eval_tokens = o.value("btf_eval_tokens", 240);
    ac.branch_isolate = o.value("branch_isolation", false);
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
    // Autonomous brain vault: each capability is independently toggleable per session (defaults to server flag, which defaults OFF).
    const std::string req_uid = o.value("user_id", std::string("default"));
    const std::string req_proj = o.value("project", std::string());
    const std::string req_hw = o.value("hardware", std::string());
    BrainVault * sess_brain = S.multi_user && req_uid != "default" ? S.multi_user->user(req_uid).brain.get() : S.brain;
    EpisodicLog * sess_ep = S.multi_user && req_uid != "default" ? S.multi_user->user(req_uid).episodic.get() : S.episodic;
    SkillStore * sess_sk = S.multi_user && req_uid != "default" ? S.multi_user->user(req_uid).skills.get() : S.skills;
    const bool br_inject = sess_brain && o.value("brain_inject", S.brain_inject);
    const bool br_tools = sess_brain && o.value("brain_tools", S.brain_tools);
    const bool br_reflect = sess_brain && o.value("brain_reflect", S.brain_reflect);
    const bool br_principles = sess_brain && o.value("brain_principles", S.brain_principles);
    const bool br_history = sess_ep && o.value("history_tools", S.history_tools);
    const bool br_async_reflect = S.sleep && o.value("brain_reflect_async", S.brain_reflect_async);
    if (br_inject || br_tools || br_reflect || br_principles || br_history) {
        rc.brain = sess_brain;
        rc.episodic = br_history ? sess_ep : nullptr;
        rc.skills = sess_sk;
        rc.brain_session_id = s.id;
        rc.brain_user_id = req_uid;
        rc.brain_project = req_proj;
        rc.brain_hardware = req_hw;
        ac.brain_inject = br_inject;
        ac.brain_tools = br_tools;
        ac.brain_reflect = br_reflect && !br_async_reflect;
        ac.brain_principles = br_principles;
        ac.history_tools = br_history;
        ac.engramer_brain_bridge = o.value("engramer_brain_bridge", false);
    }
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
    // Sampling: the session's values, else the model family's default (the old model: greedy, as before; Muse Glimmer:
    // its file's temperature 1.0, top_p 0.95, top_k 64). "seed" makes the turns' seeds independent of the agent's number.
    ac.temperature = o.value("temperature", -1.0f);
    ac.top_p = o.value("top_p", -1.0f);
    ac.top_k = o.value("top_k", -1);
    ac.seed = o.value("seed", (uint64_t) 0);
    // Reasoning. Old model: "off" or anything else (a think block). Muse Glimmer: low | medium | high | xhigh, the
    // template's Reasoning strength. Default: the old model keeps "low" as before; Muse Glimmer uses the template's own
    // default, xhigh (the model card recommends high or xhigh for coding and agentic work).
    ac.reasoning = o.value("reasoning", std::string(std::string(S.eng->chat().family()) == "chatml" ? "low" : "xhigh"));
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
            s.started_ms = unix_ms();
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
        SleepUserGuard sleep_guard(S.sleep);
        AgentResult r = s.rt->join(s.agent);
        if (sess_ep) {
            EpisodicEvent ev;
            ev.user_id = req_uid;
            ev.session_id = s.id;
            ev.project = req_proj;
            ev.hardware = req_hw;
            ev.kind = "outcome";
            ev.origin = "user";
            ev.outcome = r.status == "done" ? "success" : "failed";
            ev.text = "Goal: " + cut_utf8(goal, 1200) + "\nStatus: " + r.status + "\nFinal: " + cut_utf8(r.text, 1500);
            sess_ep->append(std::move(ev));
        }
        if (br_reflect && br_async_reflect && S.sleep) {
            AsyncReflectJob job;
            job.user_id = req_uid;
            job.session_id = s.id;
            job.project = req_proj;
            job.hardware = req_hw;
            job.transcript_summary = "Goal: " + cut_utf8(goal, 1200) + "\nResult (" + r.status + "): " + cut_utf8(r.text, 1600);
            S.sleep->enqueue_reflect(std::move(job));
        }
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
        s.ended_ms = unix_ms();
        persist_ledger(S, s, "", true);                           // while the runtime still exists
        s.cv.notify_all();
        json rec = {{"id", s.id}, {"options", s.options}, {"result", result_json(S, s)}, {"trace", s.trace}};
        {
            std::lock_guard<std::mutex> lke(s.events_mu);
            rec["events"] = s.events;
        }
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
    std::string brain_dir = std::getenv("HOUSHO_BRAIN_DIR") ? std::getenv("HOUSHO_BRAIN_DIR") : "";
    EngineConfig ec;
    ec.kv_unified = false;
    ec.quiet = true;
    int seqs = 16, ctx_per_seq = 0, port = 8088, snapshots = 4;     // ctx_per_seq 0: the model family's default (below)
    std::string host = "127.0.0.1", data_dir = "serve-data";
    double ledger_period = 2.0;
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
        else if (is("--rotate-quantum")) sc.rotate_quantum_s = (float) atof(argv[++i]);   // seconds; 0 (default): no rotation (see SchedConfig)
        else if (is("--rotate-quantum-tokens")) sc.rotate_quantum_tokens = atoi(argv[++i]);
        else if (is("--rotate-max-wait")) sc.rotate_max_wait_s = (float) atof(argv[++i]);
        else if (is("--prefill-policy")) sc.prefill_policy = atoi(argv[++i]);     // 0 equal, 1 excl SJF, 2 weighted SJF, 3 adaptive SJF
        else if (is("--prefill-aged-share")) sc.prefill_aged_share = (float) atof(argv[++i]);
        else if (is("--snapshots")) snapshots = atoi(argv[++i]);
        else if (is("--session-dir")) g_session_dir = argv[++i];     // chat sessions are written here when idle and read back when the id returns
        else if (is("--ledger-period")) ledger_period = atof(argv[++i]);     // seconds between ledger records of running sessions
        else if (is("--experience")) experience_dir = argv[++i];     // directory of the experience store (shared by all sessions)
        else if (is("--brain")) brain_dir = argv[++i];               // directory of the Obsidian-compatible brain vault (independent toggles)
        else { std::fprintf(stderr, "unknown argument %s\n", argv[i]); return 2; }
    }
    // No --model: the default model (housho/default_model.h: $HOUSHO_MODEL, else Muse Glimmer 1.5 30B in ~/models/muse/gguf).
    // Any other model, the earlier Qwen hybrid included, is selected by naming its file.
    if (ec.model_path.empty()) {
        ec.model_path = default_model_path();
        if (!std::filesystem::exists(ec.model_path)) {
            std::fprintf(stderr, "housho-serve: no --model given and the default model is not at %s\n"
                                 "usage: %s [--model <gguf>] [--seqs N] [--ctx-per-seq N] [--host H] [--port P] [--data DIR]\n"
                                 "       default model: Muse Glimmer 1.5 30B (%s); HOUSHO_MODEL=<gguf> or --model <gguf> selects another file\n",
                         ec.model_path.c_str(), argv[0], default_model_file());
            return 2;
        }
        std::fprintf(stderr, "housho-serve: no --model given, loading %s\n", ec.model_path.c_str());
    }
    if (ctx_per_seq <= 0) {
        // per model family: read the architecture from the file before the engine is sized
        std::string arch;
        try {
            arch = native::Gguf(ec.model_path).str("general.architecture");
        } catch (const std::exception & e) {
            std::fprintf(stderr, "housho-serve: %s: %s\n", ec.model_path.c_str(), e.what());
            return 2;
        }
        ctx_per_seq = default_ctx_per_seq(arch);
    }
    ec.n_seq_max = seqs;
    ec.n_ctx = seqs * ctx_per_seq;
    sc.max_snapshots = snapshots;
    std::filesystem::create_directories(data_dir);
    std::filesystem::create_directories(data_dir + "/ledger");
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
    auto env_flag = [](const char * name, bool def) {
        const char * v = std::getenv(name);
        if (!v || !*v) return def;
        return std::string(v) != "0" && std::string(v) != "false" && std::string(v) != "off";
    };
    std::unique_ptr<BrainVault> brain_vault;
    std::unique_ptr<MultiUserMemory> multi_user;
    std::unique_ptr<EpisodicLog> episodic_log;
    std::unique_ptr<SkillStore> skill_store;
    std::unique_ptr<SleepController> sleep_ctrl;
    if (!brain_dir.empty()) {
        BrainConfig bcfg;
        bcfg.auto_index = env_flag("HOUSHO_BRAIN_AUTO_INDEX", true);
        bcfg.telemetry = env_flag("HOUSHO_BRAIN_TELEMETRY", true);
        bcfg.seed_principles = env_flag("HOUSHO_BRAIN_PRINCIPLES", false);
        brain_vault.reset(new BrainVault(brain_dir, bcfg));
        multi_user.reset(new MultiUserMemory(data_dir + "/memory_users", bcfg));
        episodic_log.reset(new EpisodicLog(data_dir + "/memory_history"));
        skill_store.reset(new SkillStore(data_dir + "/memory_skills"));
        S.brain = brain_vault.get();
        S.multi_user = multi_user.get();
        S.episodic = episodic_log.get();
        S.skills = skill_store.get();
        S.brain_inject = env_flag("HOUSHO_BRAIN_INJECT", false);
        S.brain_tools = env_flag("HOUSHO_BRAIN_TOOLS", false);
        S.brain_reflect = env_flag("HOUSHO_BRAIN_REFLECT", false);
        S.brain_reflect_async = env_flag("HOUSHO_BRAIN_REFLECT_ASYNC", false);
        S.brain_principles = env_flag("HOUSHO_BRAIN_PRINCIPLES", false);
        S.brain_meditate = env_flag("HOUSHO_BRAIN_MEDITATE", false);
        S.brain_ruminate = env_flag("HOUSHO_BRAIN_RUMINATE", false);
        S.brain_dream = env_flag("HOUSHO_BRAIN_DREAM", false);
        S.brain_chat_inject = env_flag("HOUSHO_BRAIN_CHAT_INJECT", false);
        S.history_tools = env_flag("HOUSHO_HISTORY_TOOLS", false);
        S.sleep_mode = env_flag("HOUSHO_SLEEP_MODE", false);
        S.require_user_id = env_flag("HOUSHO_REQUIRE_USER_ID", false);
        S.hide_memory_ui = env_flag("HOUSHO_LIVE_HIDE_TEXT", false) && !env_flag("HOUSHO_MEMORY_UI_ALLOW_ON_HIDE_TEXT", false);
        if (const char * tf = std::getenv("HOUSHO_USER_TOKENS_FILE"); tf && *tf) {
            std::ifstream in(tf);
            std::string line;
            while (std::getline(in, line)) {
                while (!line.empty() && std::isspace((unsigned char) line.front())) line.erase(line.begin());
                while (!line.empty() && std::isspace((unsigned char) line.back())) line.pop_back();
                if (line.empty() || line[0] == '#') continue;
                const size_t eq = line.find('=');
                if (eq != std::string::npos && eq > 0 && eq + 1 < line.size()) {
                    S.user_tokens[line.substr(0, eq)] = line.substr(eq + 1);
                }
            }
        }

        SleepConfig slcfg;
        slcfg.enabled = S.sleep_mode;
        if (const char * v = std::getenv("HOUSHO_SLEEP_REFLECT_S")) slcfg.reflect_idle_s = atof(v);
        if (const char * v = std::getenv("HOUSHO_SLEEP_RUMINATE_S")) slcfg.ruminate_idle_s = atof(v);
        if (const char * v = std::getenv("HOUSHO_SLEEP_MEDITATE_S")) slcfg.meditate_idle_s = atof(v);
        if (const char * v = std::getenv("HOUSHO_SLEEP_DREAM_S")) slcfg.dream_idle_s = atof(v);
        if (const char * v = std::getenv("HOUSHO_SLEEP_MAX_DAILY_TOK")) slcfg.max_daily_tokens = atol(v);
        if (const char * v = std::getenv("HOUSHO_SLEEP_MAX_DREAMS")) slcfg.max_dreams_per_sleep = atoi(v);
        if (const char * v = std::getenv("HOUSHO_SLEEP_MAX_TOK_PER_RUN")) slcfg.max_tokens_per_run = atoi(v);
        if (const char * v = std::getenv("HOUSHO_SLEEP_MAX_RUN_S")) slcfg.max_run_seconds = atof(v);
        if (const char * v = std::getenv("HOUSHO_SLEEP_MAX_VRAM_RATIO")) slcfg.max_vram_ratio = atof(v);
        if (const char * v = std::getenv("HOUSHO_SLEEP_MAX_KV_RATIO")) slcfg.max_kv_ratio = atof(v);
        if (const char * v = std::getenv("HOUSHO_SLEEP_MAX_GPU_UTIL")) slcfg.max_gpu_util_pct = atof(v);
        if (const char * v = std::getenv("HOUSHO_SLEEP_MAX_POWER_W")) slcfg.max_gpu_power_w = atof(v);
        sleep_ctrl.reset(new SleepController(&sched, &gpu, slcfg));
        S.sleep = sleep_ctrl.get();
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

    // Ledger: records of sessions that have not ended, every period; all of them once more on SIGTERM or SIGINT,
    // after which the signal takes its default course.
    std::signal(SIGTERM, on_signal);
    std::signal(SIGINT, on_signal);
    if (!g_session_dir.empty()) {
        std::error_code ec_;
        std::filesystem::create_directories(g_session_dir, ec_);
        std::thread([&S] {
            for (;;) {
                std::this_thread::sleep_for(std::chrono::seconds(2));
                if (S.stop.load()) return;
                try { chat_relieve_kv(S, 0, nullptr); chat_persist_idle(S, atof(std::getenv("HOUSHO_SESSION_IDLE_S") ? std::getenv("HOUSHO_SESSION_IDLE_S") : "5")); } catch (const std::exception & e) { std::fprintf(stderr, "housho-serve: persist: %s\n", e.what()); }
            }
        }).detach();
    }
    std::thread ledger([&] {
        auto last = Clock::now();
        for (;;) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            const int sig = g_signal.load();
            const bool stop = S.stop.load();
            if (!sig && !stop && std::chrono::duration<double>(Clock::now() - last).count() < ledger_period) continue;
            last = Clock::now();
            std::vector<std::shared_ptr<Session>> ss;
            {
                std::lock_guard<std::mutex> lk(S.mu);
                for (auto & kv : S.sessions) ss.push_back(kv.second);
            }
            for (auto & s : ss) {
                std::lock_guard<std::mutex> lk(s->mu);
                if (s->state == "done") continue;                // its last record was written when it ended
                persist_ledger(S, *s, sig ? "server received signal " + std::to_string(sig) : stop ? "server stopped" : "", sig || stop);
            }
            if (sig) {
                std::fprintf(stderr, "housho-serve: signal %d, ledger written for %zu session(s)\n", sig, ss.size());
                std::signal(sig, SIG_DFL);
                std::raise(sig);
            }
            if (stop) break;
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

    // Whether chat requests may carry images (a client must ask: a server without this route drops them silently).
    http.Get("/v1/vision", [&](const httplib::Request &, httplib::Response & res) {
        const char * u = std::getenv("HOUSHO_VISION_URL");
        bool up = false;
        if (u && *u) {
            httplib::Client cli(u);
            cli.set_connection_timeout(2, 0);
            up = (bool) cli.Get("/");
        }
        res.set_content(json({{"vision", up}}).dump(), "application/json");
    });
    http.Post("/v1/sessions", [&](const httplib::Request & req, httplib::Response & res) {
        json o = json::parse(req.body, nullptr, false);
        if (o.is_discarded() || !o.contains("instruction")) return bad(res, 400, "body must be JSON with an instruction");
        auto s = std::make_shared<Session>();
        s->id = "s" + std::to_string(S.seq.fetch_add(1));
        s->options = o;
        s->created_ms = unix_ms();
        const int agents = o.value("agents", 1);
        // a thought fork needs a place per branch and one for the kept state
        s->places = std::min(S.capacity, (agents == 1 ? 1 : agents > 1 ? agents : 5) + (o.value("btf", false) ? std::max(2, std::min(4, o.value("btf_branches", 3))) + 2 :
                                           o.value("thought_branches", 0) > 1 ? o.value("thought_branches", 0) * (o.value("verifier_search", false) ? 2 : 1) + 1 : 0));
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
        s->last_poll_ms = unix_ms();
        std::unique_lock<std::mutex> lk(s->mu);
        s->cv.wait_for(lk, std::chrono::seconds(std::max(0, std::min(wait, 120))), [&] { return !s->out.empty() || s->state == "done"; });
        if (!s->out.empty()) {
            const ExecReq r = s->out.front();
            s->out.pop_front();
            json ev = {{"type", "exec"}, {"call_id", r.id}, {"command", json::parse(clean(r.command))}, {"timeout_s", r.timeout_s}};
            if (!r.op.empty()) { ev["op"] = r.op; ev["sandbox"] = r.sandbox; }
            res.set_content(ev.dump(), "application/json");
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
        if (!s && chat_close(S, req.matches[1])) { res.set_content("{}", "application/json"); return; }     // a chat session of that name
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

    // ---- Autonomous Brain Vault API (all features independently toggleable; uses local Scheduler + ChatFormat) ----
    auto brain_for_user = [&](const std::string & uid) -> BrainVault * {
        if (!S.brain) return nullptr;
        if (S.multi_user && !uid.empty() && uid != "default") return S.multi_user->user(uid).brain.get();
        return S.brain;
    };
    auto ep_for_user = [&](const std::string & uid) -> EpisodicLog * {
        if (!S.episodic) return nullptr;
        if (S.multi_user && !uid.empty() && uid != "default") return S.multi_user->user(uid).episodic.get();
        return S.episodic;
    };
    auto sk_for_user = [&](const std::string & uid) -> SkillStore * {
        if (!S.skills) return nullptr;
        if (S.multi_user && !uid.empty() && uid != "default") return S.multi_user->user(uid).skills.get();
        return S.skills;
    };
    auto run_local_brain_llm = [&](const std::string & sys_text, const std::string & user_text, int max_toks, long * out_toks, bool is_bg = false) -> std::string {
        const ChatFormat & fmt = eng.chat();
        ChatSystem csys;
        csys.instructions = sys_text;
        csys.reasoning = "low";
        csys.current_date = chat_today();
        const std::string prompt = fmt.system_message(csys) + fmt.user_message(user_text) + fmt.generation_prompt_direct();
        const Engine::Sampling d = eng.default_sampling();
        GenParams p;
        p.max_tokens = max_toks;
        p.temperature = d.temperature;
        p.top_p = d.top_p;
        p.top_k = d.top_k;
        const CtxId c = sched.create();
        if (is_bg && S.sleep) S.sleep->set_active_bg_ctx(c);
        const GenResult r = sched.generate(c, eng.tokenize(prompt), p).get();
        if (is_bg && S.sleep) S.sleep->set_active_bg_ctx(-1);
        sched.release(c);
        std::vector<Token> toks = r.tokens;
        if (r.reason == StopReason::Eog && !toks.empty()) toks.pop_back();
        if (out_toks) *out_toks = (long) r.tokens.size();
        housho_trace({{"kind", "brain_llm"}, {"background", is_bg}, {"prompt", prompt}, {"reply_raw", eng.detokenize(r.tokens, true)}});
        return eng.detokenize(toks, false);
    };

    // Start preemptible Sleep Mode background controller (idle until enabled or /sleep invoked)
    if (S.sleep) {
        S.sleep->start([&](SleepState phase, const std::atomic<bool> & cancel, std::string * summary) -> long {
            if (cancel.load() || !S.brain || S.brain->frozen()) return 0;
            long toks = 0;
            const bool loop_on = std::getenv("HOUSHO_MEMORY_LOOP") && *std::getenv("HOUSHO_MEMORY_LOOP");
            if (loop_on && S.multi_user && (phase == SleepState::Reflecting || phase == SleepState::Ruminating)) {
                ConsolidateReport all;
                for (const std::string & uid : S.multi_user->list_users()) {
                    if (cancel.load()) break;
                    UserMemorySpace & sp = S.multi_user->user(uid);
                    const ConsolidateReport r = consolidate(*sp.episodic, *sp.brain, uid, [&](const std::string & sy, const std::string & us) {
                        long t = 0;
                        const std::string reply = run_local_brain_llm(sy, us, 1200, &t, true);
                        toks += t;
                        std::fprintf(stderr, "housho-serve: consolidate prompt>>>\n%s\n<<<reply>>>\n%s\n<<<\n", us.c_str(), reply.c_str());
                        return cancel.load() ? std::string() : reply;
                    });
                    all.episodes += r.episodes, all.written += r.written, all.reinforced += r.reinforced, all.rejected += r.rejected, all.helped += r.helped, all.failed += r.failed;
                }
                if (summary) *summary = "consolidated: episodes " + std::to_string(all.episodes) + ", written " + std::to_string(all.written) + ", reinforced " + std::to_string(all.reinforced) + ", rejected " + std::to_string(all.rejected) + ", helped " + std::to_string(all.helped) + ", failed " + std::to_string(all.failed);
                std::fprintf(stderr, "housho-serve: %s\n", summary ? summary->c_str() : "");
            } else if (phase == SleepState::Reflecting) {
                AsyncReflectJob job;
                if (S.sleep->pop_reflect(&job)) {
                    BrainVault * bv = brain_for_user(job.user_id);
                    if (bv && !bv->frozen()) {
                        const std::string reply = run_local_brain_llm(
                            "Reflect on a completed session. Emit ITEM/ROUTE/SLUG/CONTENT/END_ITEM or NONE.",
                            job.transcript_summary, 600, &toks, true);
                        if (!cancel.load()) {
                            std::vector<ReflectionAction> skc;
                            auto w = bv->apply_reflection(BrainVault::parse_reflection(reply), job.session_id, &skc);
                            if (auto * sk = sk_for_user(job.user_id)) {
                                for (const auto & c : skc) sk->propose_candidate(c.slug, c.content, "async reflect");
                            }
                            if (summary) *summary = "reflected " + std::to_string(w.size()) + " note(s)";
                        }
                    }
                } else if (summary) {
                    *summary = "no queued reflect jobs";
                }
            } else if (phase == SleepState::Ruminating) {
                const auto rep = S.brain->ruminate_scan(S.data_dir, S.experience, 2, S.episodic);
                if (summary) *summary = "scanned " + std::to_string(rep.sessions_scanned) + " sessions, " + std::to_string(rep.patterns.size()) + " patterns";
            } else if (phase == SleepState::Meditating) {
                const auto rep = S.brain->audit();
                if (!rep.early_exit && !cancel.load()) {
                    const std::string reply = run_local_brain_llm(
                        "Audit and distill a knowledge vault.", rep.render(), 600, &toks, true);
                    if (!cancel.load()) S.brain->apply_reflection(BrainVault::parse_reflection(reply), "sleep-meditate");
                }
                if (summary) *summary = "audited " + std::to_string(rep.total_notes) + " notes (" + std::to_string(rep.items.size()) + " flagged)";
            } else if (phase == SleepState::Dreaming) {
                if (!S.brain_dream) {
                    if (summary) *summary = "skipped: HOUSHO_BRAIN_DREAM=0";
                } else if (!cancel.load()) {
                    static std::mutex dream_mu;
                    static std::string last_dream_digest;
                    const std::string cur_digest = S.brain->digest();
                    bool same_digest = false;
                    {
                        std::lock_guard<std::mutex> dlk(dream_mu);
                        same_digest = (!last_dream_digest.empty() && last_dream_digest == cur_digest);
                    }
                    if (same_digest) {
                        if (summary) *summary = "skipped: brain digest unchanged since last dream";
                    } else {
                        const std::string snap = S.brain->snapshot("experiments").substr(0, 6000);
                        if (!snap.empty()) {
                            const std::string reply = run_local_brain_llm(
                                "Synthesize one testable cross-experience engineering hypothesis. Never claim verified.",
                                "Experiments:\n" + snap + "\nEmit HYPOTHESIS / FALSIFIABLE / VERIFY lines.", 500, &toks, true);
                            if (!cancel.load() && !reply.empty()) {
                                DreamHypothesis dh;
                                dh.slug = "dream-hypothesis-" + std::to_string(unix_ms() / 1000);
                                dh.hypothesis = reply.substr(0, 120);
                                dh.rationale = reply;
                                dh.falsifiable_condition = "Measured regression or zero gain on controlled A/B";
                                dh.verification_method = "Controlled multi-seed A/B benchmark";
                                std::string derr;
                                const bool wrote = S.brain->write_hypothesis(dh, &derr);
                                {
                                    std::lock_guard<std::mutex> dlk(dream_mu);
                                    last_dream_digest = S.brain->digest();
                                }
                                if (summary) *summary = wrote ? "dream hypothesis written" : ("dream skipped: " + derr);
                            } else if (summary) {
                                *summary = "dream cycle empty/cancelled";
                            }
                        } else if (summary) {
                            *summary = "skipped: no experiments notes";
                        }
                    }
                }
            } else if (phase == SleepState::Validating) {
                if (S.brain->config().auto_index) S.brain->rebuild_index();
                if (summary) *summary = "validated vault integrity";
            }
            return toks;
        });
    }

    http.Get("/v1/brain", [&](const httplib::Request &, httplib::Response & res) {
        if (!S.brain) { bad(res, 404, "no brain vault configured (--brain)"); return; }
        const BrainStats st = S.brain->stats();
        res.set_content(json({
            {"dir", S.brain->dir()}, {"notes", st.notes}, {"principles", st.principles}, {"codebase", st.codebase},
            {"rules", st.rules}, {"plans", st.plans}, {"backlog", st.backlog}, {"other", st.other},
            {"total_reads", st.total_reads}, {"total_writes", st.total_writes}, {"total_deletes", st.total_deletes},
            {"index_rebuilds", st.index_rebuilds}, {"frozen", st.frozen}, {"digest", st.digest}, {"index_digest", st.index_digest},
            {"toggles", {{"inject", S.brain_inject}, {"tools", S.brain_tools}, {"reflect", S.brain_reflect},
                         {"principles", S.brain_principles}, {"meditate", S.brain_meditate}, {"ruminate", S.brain_ruminate},
                         {"chat_inject", S.brain_chat_inject}, {"auto_index", S.brain->config().auto_index},
                         {"telemetry", S.brain->config().telemetry}}}
        }).dump(1), "application/json");
    });
    http.Get("/v1/brain/index", [&](const httplib::Request &, httplib::Response & res) {
        if (!S.brain) { bad(res, 404, "no brain vault"); return; }
        res.set_content(json({{"index", S.brain->read_index()}, {"index_digest", S.brain->index_digest()}}).dump(1), "application/json");
    });
    http.Get("/v1/brain/search", [&](const httplib::Request & req, httplib::Response & res) {
        if (!S.brain) { bad(res, 404, "no brain vault"); return; }
        const std::string q = req.has_param("q") ? req.get_param_value("q") : std::string();
        const int k = req.has_param("k") ? std::max(1, std::min(20, atoi(req.get_param_value("k").c_str()))) : 6;
        const std::string sec = req.has_param("section") ? req.get_param_value("section") : std::string();
        json arr = json::array();
        for (const auto & h : S.brain->search(q, k, sec)) {
            arr.push_back({{"slug", h.slug}, {"title", h.title}, {"score", h.score}, {"reads", h.reads},
                           {"verified", h.verified}, {"failed", h.failed}, {"snippet", json::parse(clean(h.snippet))}});
        }
        res.set_content(json({{"hits", arr}}).dump(1), "application/json");
    });
    http.Get("/v1/brain/note", [&](const httplib::Request & req, httplib::Response & res) {
        const std::string uid = req.has_param("user_id") ? req.get_param_value("user_id") : std::string("default");
        std::string aerr;
        if (int ac = verify_user_auth(S, req, uid, &aerr); ac != 200) { bad(res, ac, aerr); return; }
        BrainVault * bv = brain_for_user(uid);
        if (!bv) { bad(res, 404, "no brain vault"); return; }
        const std::string slug = req.has_param("slug") ? req.get_param_value("slug") : std::string();
        BrainNote n;
        if (slug.empty() || !bv->read_note(slug, &n, true)) { bad(res, 404, "no such brain note"); return; }
        json srcs = json::array();
        for (const auto & src : n.sources) srcs.push_back({{"session_id", src.session_id}, {"event_id", src.event_id}, {"kind", src.kind}});
        res.set_content(json({{"id", n.id}, {"slug", n.slug}, {"title", n.title}, {"section", n.section}, {"type", n.type},
                              {"status", n.status}, {"scope", n.scope}, {"project", n.project}, {"hardware", n.hardware},
                              {"model", n.model}, {"pinned", n.pinned}, {"disabled", n.disabled},
                              {"evidence_count", n.evidence_count}, {"success_count", n.success_count}, {"failure_count", n.failure_count},
                              {"sources", srcs}, {"supersedes", n.supersedes}, {"contradicts", n.contradicts},
                              {"lines", n.lines}, {"links", n.links}, {"content", json::parse(clean(n.content))}}).dump(1), "application/json");
    });
    http.Post("/v1/brain/note", [&](const httplib::Request & req, httplib::Response & res) {
        json o = json::parse(req.body, nullptr, false);
        const std::string uid = o.is_object() ? o.value("user_id", std::string("default")) : std::string("default");
        std::string aerr;
        if (int ac = verify_user_auth(S, req, uid, &aerr); ac != 200) { bad(res, ac, aerr); return; }
        BrainVault * bv = brain_for_user(uid);
        if (!bv) { bad(res, 404, "no brain vault"); return; }
        if (bv->frozen()) { bad(res, 409, "brain vault is frozen"); return; }
        if (o.is_discarded() || !o.contains("slug") || !o.contains("content")) { bad(res, 400, "need slug and content"); return; }
        BrainNote n;
        n.slug = o["slug"].get<std::string>();
        n.content = o["content"].get<std::string>();
        n.project = o.value("project", std::string());
        n.hardware = o.value("hardware", std::string());
        n.model = o.value("model", std::string());
        n.scope = o.value("scope", std::string("user"));
        n.status = o.value("status", std::string("observed"));
        if (o.contains("source") && o["source"].is_string() && !o["source"].get<std::string>().empty()) {
            n.sources.push_back({o["source"].get<std::string>(), o.value("event_id", (uint64_t) 0), o.value("source_kind", std::string("observation"))});
        }
        std::string err;
        if (!bv->write_note_structured(std::move(n), o.value("allow_verified", false), &err)) {
            bad(res, 400, err);
            return;
        }
        res.set_content(json({{"slug", BrainVault::normalize_slug(o["slug"].get<std::string>())},
                              {"index_digest", bv->index_digest()}, {"digest", bv->digest()}}).dump(1), "application/json");
    });
    http.Delete("/v1/brain/note", [&](const httplib::Request & req, httplib::Response & res) {
        const std::string uid = req.has_param("user_id") ? req.get_param_value("user_id") : std::string("default");
        std::string aerr;
        if (int ac = verify_user_auth(S, req, uid, &aerr); ac != 200) { bad(res, ac, aerr); return; }
        BrainVault * bv = brain_for_user(uid);
        if (!bv) { bad(res, 404, "no brain vault"); return; }
        if (bv->frozen()) { bad(res, 409, "brain vault is frozen"); return; }
        const std::string slug = req.has_param("slug") ? req.get_param_value("slug") : std::string();
        std::string err;
        if (slug.empty() || !bv->delete_note(slug, &err)) { bad(res, 404, err.empty() ? "no such brain note" : err); return; }
        res.set_content(json({{"deleted", slug}, {"index_digest", bv->index_digest()}}).dump(1), "application/json");
    });
    http.Post("/v1/brain/seed", [&](const httplib::Request &, httplib::Response & res) {
        if (!S.brain) { bad(res, 404, "no brain vault"); return; }
        if (S.brain->frozen()) { bad(res, 409, "brain vault is frozen"); return; }
        const int created = S.brain->seed_starter_principles();
        res.set_content(json({{"created", created}, {"digest", S.brain->digest()}, {"index_digest", S.brain->index_digest()}}).dump(1), "application/json");
    });
    http.Post("/v1/brain/audit", [&](const httplib::Request & req, httplib::Response & res) {
        if (!S.brain) { bad(res, 404, "no brain vault"); return; }
        json o = json::parse(req.body.empty() ? "{}" : req.body, nullptr, false);
        const std::string ws = o.is_object() ? o.value("workspace", std::string()) : std::string();
        const int min_s = o.is_object() ? o.value("min_sessions_for_stale", 5) : 5;
        const BrainAuditReport rep = S.brain->audit(ws, min_s);
        json items = json::array();
        for (const auto & it : rep.items) items.push_back({{"slug", it.slug}, {"category", it.category}, {"reason", it.reason}, {"action", it.action}});
        res.set_content(json({{"total_notes", rep.total_notes}, {"early_exit", rep.early_exit}, {"orphaned", rep.orphaned},
                              {"broken_links", rep.broken_links}, {"verbose", rep.verbose}, {"redundant", rep.redundant},
                              {"stale", rep.stale}, {"missing_paths", rep.missing_paths}, {"items", items}}).dump(1), "application/json");
    });
    http.Post("/v1/brain/meditate", [&](const httplib::Request & req, httplib::Response & res) {
        if (!S.brain) { bad(res, 404, "no brain vault"); return; }
        if (!S.brain_meditate) { bad(res, 403, "brain_meditate is disabled (set HOUSHO_BRAIN_MEDITATE=1)"); return; }
        json o = json::parse(req.body.empty() ? "{}" : req.body, nullptr, false);
        const std::string ws = o.is_object() ? o.value("workspace", std::string()) : std::string();
        const bool force = o.is_object() && o.value("force", false);
        const bool apply = o.is_object() && o.value("apply", false);
        if (apply && S.brain->frozen()) { bad(res, 409, "brain vault is frozen"); return; }
        const BrainAuditReport rep = S.brain->audit(ws);
        bool ran_llm = false;
        long llm_tokens = 0;
        std::string review_text;
        std::vector<std::string> applied;
        if (force || !rep.early_exit) {
            ran_llm = true;
            std::string snap = S.brain->snapshot();
            if (snap.size() > 14000) snap = snap.substr(0, 14000) + "\n[... truncated ...]\n";
            const std::string user_msg =
                "Audit report:\n" + rep.render() + "\nVault snapshot:\n" + snap +
                "\nSynthesize missing [[wikilinks]], note principle tensions, and distill any genuinely independent new principle evidenced by >=2 notes.\n"
                "If proposing notes/updates, emit ITEM / ROUTE: BRAIN|PRINCIPLE|RULE / SLUG: ... / CONTENT: ... / END_ITEM blocks; otherwise emit NONE.";
            review_text = run_local_brain_llm("You audit and distill a persistent engineering knowledge vault. Be concise and high-signal.",
                                              user_msg, 800, &llm_tokens);
            if (apply) {
                applied = S.brain->apply_reflection(BrainVault::parse_reflection(review_text), "meditate");
                if (S.brain->config().auto_index) S.brain->rebuild_index();
            }
        }
        res.set_content(json({{"total_notes", rep.total_notes}, {"flagged", rep.items.size()}, {"early_exit", rep.early_exit},
                              {"ran_llm", ran_llm}, {"llm_tokens", llm_tokens}, {"applied", applied},
                              {"audit_summary", rep.render()}, {"review", json::parse(clean(review_text))}}).dump(1), "application/json");
    });
    http.Post("/v1/brain/ruminate", [&](const httplib::Request & req, httplib::Response & res) {
        if (!S.brain) { bad(res, 404, "no brain vault"); return; }
        if (!S.brain_ruminate) { bad(res, 403, "brain_ruminate is disabled (set HOUSHO_BRAIN_RUMINATE=1)"); return; }
        json o = json::parse(req.body.empty() ? "{}" : req.body, nullptr, false);
        const int min_freq = o.is_object() ? o.value("min_freq", 2) : 2;
        const bool use_llm = o.is_object() && o.value("use_llm", false);
        const bool apply = o.is_object() && o.value("apply", false);
        if (apply && S.brain->frozen()) { bad(res, 409, "brain vault is frozen"); return; }
        const RuminateReport rep = S.brain->ruminate_scan(S.data_dir, S.experience, min_freq);
        json pats = json::array();
        std::string novel_summary;
        for (const auto & p : rep.patterns) {
            pats.push_back({{"kind", p.kind}, {"signature", p.signature}, {"sample", json::parse(clean(p.sample))},
                            {"count", p.count}, {"sessions", p.sessions}, {"already_in_brain", p.already_in_brain}});
            if (!p.already_in_brain && novel_summary.size() < 6000) {
                novel_summary += "- [" + p.kind + ", freq=" + std::to_string(p.count) + "] " + p.sample + "\n";
            }
        }
        long llm_tokens = 0;
        std::string llm_reply;
        std::vector<std::string> applied;
        if (use_llm && !novel_summary.empty()) {
            const std::string user_msg =
                "Recurring patterns mined from past HOUSHO sessions (not yet in brain/):\n" + novel_summary +
                "\nDistill only high-signal durable patterns into 1-3 notes using:\n"
                "ITEM\nROUTE: BRAIN | PRINCIPLE | RULE | BACKLOG\nSLUG: section/topic-slug\nCONTENT:\n# Title\n- bullets\nEND_ITEM\nOr emit NONE.";
            llm_reply = run_local_brain_llm("You mine recurring engineering lessons from past agent sessions into concise brain vault notes.",
                                            user_msg, 700, &llm_tokens);
            if (apply) applied = S.brain->apply_reflection(BrainVault::parse_reflection(llm_reply), "ruminate");
        }
        res.set_content(json({{"sessions_scanned", rep.sessions_scanned}, {"experiences_scanned", rep.experiences_scanned},
                              {"patterns", pats}, {"llm_tokens", llm_tokens}, {"applied", applied},
                              {"synthesis", json::parse(clean(llm_reply))}}).dump(1), "application/json");
    });
    http.Post("/v1/brain/outcome", [&](const httplib::Request & req, httplib::Response & res) {
        if (!S.brain) { bad(res, 404, "no brain vault"); return; }
        if (S.brain->frozen()) { bad(res, 409, "brain vault is frozen"); return; }
        json o = json::parse(req.body, nullptr, false);
        if (o.is_discarded() || !o.contains("slugs") || !o["slugs"].is_array()) { bad(res, 400, "need slugs array and outcome"); return; }
        std::vector<std::string> slugs;
        for (const auto & x : o["slugs"]) if (x.is_string()) slugs.push_back(x.get<std::string>());
        const bool ok = S.brain->record_session_outcome(slugs, o.value("outcome", std::string("unverified")));
        res.set_content(json({{"updated", ok}, {"digest", S.brain->digest()}}).dump(1), "application/json");
    });
    http.Post("/v1/brain/freeze", [&](const httplib::Request &, httplib::Response & res) {
        if (!S.brain) { bad(res, 404, "no brain vault"); return; }
        res.set_content(json({{"digest", S.brain->freeze()}, {"frozen", true}}).dump(1), "application/json");
    });

    // ---- Extended Autonomous Memory Endpoints: Dream, Sleep, Skills, History, Dashboard, 12 Commands ----
    http.Get("/ui/memory", [&](const httplib::Request &, httplib::Response & res) {
        if (S.hide_memory_ui) { bad(res, 403, "memory dashboard disabled when HOUSHO_LIVE_HIDE_TEXT=1"); return; }
        res.set_content(kMemoryUi, "text/html; charset=utf-8");
    });
    http.Get("/v1/memory/dashboard", [&](const httplib::Request & req, httplib::Response & res) {
        if (S.hide_memory_ui) { bad(res, 403, "memory dashboard disabled when HOUSHO_LIVE_HIDE_TEXT=1"); return; }
        const std::string uid = req.has_param("user_id") ? req.get_param_value("user_id") : std::string("default");
        std::string aerr;
        if (int ac = verify_user_auth(S, req, uid, &aerr); ac != 200) { bad(res, ac, aerr); return; }
        const std::string sec = req.has_param("section") ? req.get_param_value("section") : std::string();
        BrainVault * bv = brain_for_user(uid);
        if (!bv) { bad(res, 404, "no brain vault configured (--brain)"); return; }
        const BrainStats st = bv->stats();
        json notes_arr = json::array();
        for (const auto & n : bv->list_notes(sec, true)) {
            notes_arr.push_back({{"slug", n.slug}, {"title", n.title}, {"status", n.status}, {"scope", n.scope},
                                 {"hardware", n.hardware}, {"project", n.project}, {"pinned", n.pinned},
                                 {"disabled", n.disabled}, {"success", n.success_count}, {"failure", n.failure_count}});
        }
        json hyps = json::array();
        for (const auto & h : bv->list_notes("hypotheses", false)) {
            hyps.push_back({{"slug", h.slug}, {"title", h.title}, {"status", h.status}});
        }
        json confs = json::array();
        for (const auto & c : bv->list_conflicts()) confs.push_back(json::array({c.first, c.second}));
        json sk_act = json::array(), sk_cand = json::array(), sk_rej = json::array();
        if (auto * sk = sk_for_user(uid)) {
            for (const auto & r : sk->list_skills("active")) sk_act.push_back(r.name);
            for (const auto & r : sk->list_skills("candidates")) sk_cand.push_back(r.name);
            for (const auto & r : sk->list_skills("rejected")) sk_rej.push_back(r.name);
        }
        json sl = json::object();
        if (S.sleep) {
            const auto t = S.sleep->telemetry();
            sl = {{"state", to_string(t.state)}, {"enabled", t.enabled}, {"paused", t.paused},
                  {"idle_s", t.idle_s}, {"preemptions", t.preemptions}, {"last_preempt_ms", t.last_preempt_ms},
                  {"reflect_tokens", t.reflect_tokens}, {"bg_tokens_total", t.bg_tokens_total},
                  {"bg_tokens_today", t.bg_tokens_today}, {"bg_inference_s", t.bg_inference_s},
                  {"reflect_runs", t.reflect_runs}, {"ruminate_runs", t.ruminate_runs},
                  {"meditate_runs", t.meditate_runs}, {"dream_runs", t.dream_runs},
                  {"pending_reflect_jobs", t.pending_reflect_jobs}, {"last_action", t.last_action},
                  {"last_skip_reason", t.last_skip_reason}};
        }
        const GpuMemory g = gpu.read();
        const EpisodicLog * ep = ep_for_user(uid);
        res.set_content(json({
            {"user_id", uid},
            {"brain", {{"notes", st.notes}, {"principles", st.principles}, {"knowledge", st.knowledge},
                       {"experiments", st.experiments}, {"failures", st.failures}, {"decisions", st.decisions},
                       {"hypotheses", st.hypotheses}, {"hardware", st.hardware}, {"rules", st.rules},
                       {"archive", st.archive}, {"verified_notes", st.verified_notes},
                       {"disputed_notes", st.disputed_notes}, {"pinned_notes", st.pinned_notes},
                       {"disabled_notes", st.disabled_notes}, {"frozen", st.frozen}}},
            {"sleep", sl}, {"notes", notes_arr}, {"hypotheses", hyps}, {"conflicts", confs},
            {"skills_active", sk_act}, {"skills_candidates", sk_cand}, {"skills_rejected", sk_rej},
            {"episodic_events", ep ? ep->size() : 0}, {"gpu_mem_used", g.used}
        }).dump(1), "application/json");
    });
    http.Post("/v1/memory/note/action", [&](const httplib::Request & req, httplib::Response & res) {
        if (S.hide_memory_ui) { bad(res, 403, "memory endpoints disabled when HOUSHO_LIVE_HIDE_TEXT=1"); return; }
        json o = json::parse(req.body, nullptr, false);
        const std::string uid = o.is_object() ? o.value("user_id", std::string("default")) : std::string("default");
        BrainVault * bv = brain_for_user(uid);
        if (!bv) { bad(res, 404, "no brain vault"); return; }
        if (o.is_discarded() || !o.contains("slug") || !o.contains("action")) { bad(res, 400, "need slug and action"); return; }
        const std::string slug = o["slug"].get<std::string>();
        const std::string act = o["action"].get<std::string>();
        std::string err;
        bool ok = false;
        if (act == "pin") ok = bv->set_pinned(slug, o.value("value", true), &err);
        else if (act == "disable") ok = bv->set_disabled(slug, o.value("value", true), &err);
        else if (act == "archive") ok = bv->archive_note(slug, o.value("reason", std::string()), &err);
        else if (act == "restore") ok = bv->restore_note(slug, &err);
        else if (act == "verify") ok = bv->verify_note(slug, {o.value("session_id", std::string("manual")), o.value("event_id", (uint64_t) 0), o.value("kind", std::string("experiment"))}, &err);
        else if (act == "link") ok = bv->link_notes(slug, o.value("target", std::string()), o.value("relation", std::string("related")), &err);
        else { bad(res, 400, "unknown action"); return; }
        if (!ok) { bad(res, 400, err); return; }
        res.set_content(json({{"ok", true}, {"slug", slug}, {"action", act}}).dump(1), "application/json");
    });
    http.Post("/v1/memory/dream", [&](const httplib::Request & req, httplib::Response & res) {
        if (S.hide_memory_ui) { bad(res, 403, "memory endpoints disabled when HOUSHO_LIVE_HIDE_TEXT=1"); return; }
        json o = json::parse(req.body.empty() ? "{}" : req.body, nullptr, false);
        const std::string uid = o.is_object() ? o.value("user_id", std::string("default")) : std::string("default");
        BrainVault * bv = brain_for_user(uid);
        if (!bv) { bad(res, 404, "no brain vault"); return; }
        if (!S.brain_dream && !(o.is_object() && o.value("force", false))) { bad(res, 403, "brain_dream is disabled (set HOUSHO_BRAIN_DREAM=1)"); return; }
        if (bv->frozen()) { bad(res, 409, "brain vault is frozen"); return; }
        DreamHypothesis dh;
        if (o.is_object() && o.contains("hypothesis") && o["hypothesis"].is_string()) {
            dh.slug = o.value("slug", std::string());
            dh.hypothesis = o["hypothesis"].get<std::string>();
            if (o.contains("inspirations") && o["inspirations"].is_array()) {
                for (const auto & x : o["inspirations"]) if (x.is_string()) dh.inspirations.push_back(x.get<std::string>());
            }
            dh.rationale = o.value("rationale", std::string());
            dh.falsifiable_condition = o.value("falsifiable_condition", std::string("No measurable gain on controlled A/B"));
            dh.verification_method = o.value("verification_method", std::string("Multi-seed controlled benchmark"));
            dh.compute_resources = o.value("compute_resources", std::string());
            dh.expected_improvement = o.value("expected_improvement", std::string());
            dh.diff_from_tried = o.value("diff_from_tried", std::string());
            dh.project = o.value("project", std::string());
            dh.hardware = o.value("hardware", std::string());
            dh.model = o.value("model", std::string());
        } else {
            long toks = 0;
            const std::string snap = bv->snapshot().substr(0, 8000);
            const std::string reply = run_local_brain_llm(
                "Propose one novel, falsifiable cross-experience engineering hypothesis. Never claim verified.",
                "Vault knowledge:\n" + snap + "\nWrite a concise hypothesis combining two distinct findings.", 500, &toks);
            dh.slug = "dream-" + std::to_string(unix_ms() / 1000);
            dh.hypothesis = reply.empty() ? "Cross-hardware memory layout hypothesis" : reply.substr(0, 120);
            dh.rationale = reply;
            dh.falsifiable_condition = "Zero gain or numerical regression on A/B benchmark";
            dh.verification_method = "Controlled multi-seed A/B comparison";
        }
        std::string err;
        if (!bv->write_hypothesis(dh, &err)) { bad(res, 400, err); return; }
        res.set_content(json({{"ok", true}, {"slug", dh.slug}, {"status", "hypothesis"}}).dump(1), "application/json");
    });
    http.Get("/v1/memory/sleep", [&](const httplib::Request &, httplib::Response & res) {
        if (S.hide_memory_ui) { bad(res, 403, "memory endpoints disabled when HOUSHO_LIVE_HIDE_TEXT=1"); return; }
        if (!S.sleep) { bad(res, 404, "sleep controller unavailable (--brain required)"); return; }
        const auto t = S.sleep->telemetry();
        res.set_content(json({{"state", to_string(t.state)}, {"enabled", t.enabled}, {"paused", t.paused},
                              {"active_user_requests", t.active_user_requests}, {"idle_s", t.idle_s},
                              {"preemptions", t.preemptions}, {"last_preempt_ms", t.last_preempt_ms},
                              {"reflect_tokens", t.reflect_tokens}, {"bg_tokens_total", t.bg_tokens_total},
                              {"bg_tokens_today", t.bg_tokens_today}, {"bg_inference_s", t.bg_inference_s},
                              {"last_action", t.last_action}, {"last_skip_reason", t.last_skip_reason}}).dump(1), "application/json");
    });
    http.Post("/v1/memory/sleep", [&](const httplib::Request & req, httplib::Response & res) {
        if (S.hide_memory_ui) { bad(res, 403, "memory endpoints disabled when HOUSHO_LIVE_HIDE_TEXT=1"); return; }
        if (!S.sleep) { bad(res, 404, "sleep controller unavailable"); return; }
        json o = json::parse(req.body.empty() ? "{}" : req.body, nullptr, false);
        const std::string act = o.is_object() ? o.value("action", std::string("sleep")) : std::string("sleep");
        if (act == "wake") S.sleep->force_wake();
        else S.sleep->force_sleep();
        res.set_content(json({{"state", to_string(S.sleep->state())}, {"action", act}}).dump(1), "application/json");
    });
    http.Get("/v1/memory/skills", [&](const httplib::Request & req, httplib::Response & res) {
        if (S.hide_memory_ui) { bad(res, 403, "memory endpoints disabled when HOUSHO_LIVE_HIDE_TEXT=1"); return; }
        const std::string uid = req.has_param("user_id") ? req.get_param_value("user_id") : std::string("default");
        auto * sk = sk_for_user(uid);
        if (!sk) { bad(res, 404, "skill store unavailable"); return; }
        auto to_arr = [](const std::vector<SkillRecord> & v) {
            json a = json::array();
            for (const auto & r : v) a.push_back({{"name", r.name}, {"stage", r.stage}, {"content", r.content}});
            return a;
        };
        res.set_content(json({{"active", to_arr(sk->list_skills("active"))},
                              {"candidates", to_arr(sk->list_skills("candidates"))},
                              {"history", to_arr(sk->list_skills("history"))},
                              {"rejected", to_arr(sk->list_skills("rejected"))}}).dump(1), "application/json");
    });
    http.Post("/v1/memory/skills", [&](const httplib::Request & req, httplib::Response & res) {
        if (S.hide_memory_ui) { bad(res, 403, "memory endpoints disabled when HOUSHO_LIVE_HIDE_TEXT=1"); return; }
        json o = json::parse(req.body, nullptr, false);
        const std::string uid = o.is_object() ? o.value("user_id", std::string("default")) : std::string("default");
        auto * sk = sk_for_user(uid);
        if (!sk) { bad(res, 404, "skill store unavailable"); return; }
        if (o.is_discarded() || !o.contains("action") || !o.contains("name")) { bad(res, 400, "need action and name"); return; }
        const std::string act = o["action"].get<std::string>();
        const std::string name = o["name"].get<std::string>();
        std::string err;
        bool ok = false;
        if (act == "propose") ok = sk->propose_candidate(name, o.value("content", std::string()), o.value("rationale", std::string()), &err, o.value("from_untrusted_external", false));
        else if (act == "promote") ok = sk->promote_candidate(name, o.value("score_before", 0.0), o.value("score_after", 0.0), &err);
        else if (act == "reject") ok = sk->reject_candidate(name, o.value("reason", std::string("rejected")), &err);
        else { bad(res, 400, "unknown skill action"); return; }
        if (!ok) { bad(res, 400, err); return; }
        res.set_content(json({{"ok", true}, {"name", name}, {"action", act}}).dump(1), "application/json");
    });
    http.Get("/v1/memory/history", [&](const httplib::Request & req, httplib::Response & res) {
        if (S.hide_memory_ui) { bad(res, 403, "memory endpoints disabled when HOUSHO_LIVE_HIDE_TEXT=1"); return; }
        const std::string uid = req.has_param("user_id") ? req.get_param_value("user_id") : std::string("default");
        std::string aerr;
        if (int ac = verify_user_auth(S, req, uid, &aerr); ac != 200) { bad(res, ac, aerr); return; }
        auto * ep = ep_for_user(uid);
        if (!ep) { bad(res, 404, "episodic log unavailable"); return; }
        const std::string mode = req.has_param("mode") ? req.get_param_value("mode") : std::string("search");
        const std::string q = req.has_param("q") ? req.get_param_value("q") : std::string();
        if (mode == "read") {
            const uint64_t id = req.has_param("event_id") ? (uint64_t) std::strtoull(req.get_param_value("event_id").c_str(), nullptr, 10) : 0;
            EpisodicEvent ev;
            if (!ep->read(id, &ev)) { bad(res, 404, "no such event"); return; }
            res.set_content(json({{"event_id", ev.event_id}, {"session_id", ev.session_id}, {"project", ev.project},
                                  {"kind", ev.kind}, {"hardware", ev.hardware}, {"model", ev.model},
                                  {"tool", ev.tool}, {"outcome", ev.outcome}, {"text", json::parse(clean(ev.text))}}).dump(1), "application/json");
            return;
        }
        std::vector<HistoryHit> hits;
        if (mode == "project") hits = ep->by_project(q, 20, uid);
        else if (mode == "session") hits = ep->by_session(q, 50, uid);
        else if (mode == "error") hits = ep->by_error(q, 20, uid);
        else if (mode == "tool") hits = ep->by_tool(q, 20, uid);
        else if (mode == "model") hits = ep->by_model(q, 20, uid);
        else if (mode == "hardware") hits = ep->by_hardware(q, 20, uid);
        else hits = ep->search(q, 15, uid, true);
        json arr = json::array();
        for (const auto & h : hits) {
            arr.push_back({{"event_id", h.event_id}, {"session_id", h.session_id}, {"project", h.project},
                           {"kind", h.kind}, {"hardware", h.hardware}, {"model", h.model},
                           {"snippet", json::parse(clean(h.snippet))}});
        }
        res.set_content(json({{"mode", mode}, {"hits", arr}}).dump(1), "application/json");
    });
    // Unified 12 slash-command dispatcher: /reflect /ruminate /meditate /dream /sleep /wake /brain /memory /forget /skills /hypotheses /memory-stats
    http.Post("/v1/memory/command", [&](const httplib::Request & req, httplib::Response & res) {
        if (S.hide_memory_ui) { bad(res, 403, "memory endpoints disabled when HOUSHO_LIVE_HIDE_TEXT=1"); return; }
        json o = json::parse(req.body, nullptr, false);
        const std::string uid = o.is_object() ? o.value("user_id", std::string("default")) : std::string("default");
        std::string aerr;
        if (int ac = verify_user_auth(S, req, uid, &aerr); ac != 200) { bad(res, ac, aerr); return; }
        BrainVault * bv = brain_for_user(uid);
        if (!bv) { bad(res, 404, "no brain vault configured (--brain)"); return; }
        if (o.is_discarded() || !o.contains("command") || !o["command"].is_string()) { bad(res, 400, "need command"); return; }
        const std::string raw = o["command"].get<std::string>();
        std::istringstream iss(raw);
        std::string cmd;
        iss >> cmd;
        std::string rest;
        std::getline(iss, rest);
        while (!rest.empty() && std::isspace((unsigned char) rest.front())) rest.erase(rest.begin());
        std::string out;
        if (cmd == "/brain") out = bv->read_index();
        else if (cmd == "/memory") out = rest.empty() ? bv->read_index() : BrainVault::render_hits(bv->search(rest, 8));
        else if (cmd == "/forget") {
            std::string err;
            out = bv->archive_note(rest, "archived via /forget", &err) ? ("archived: " + rest) : ("error: " + err);
        } else if (cmd == "/hypotheses") {
            for (const auto & h : bv->list_notes("hypotheses", false)) out += "- [[" + h.slug + "]] (" + h.status + ") " + h.title + "\n";
            if (out.empty()) out = "(no hypotheses)";
        } else if (cmd == "/skills") {
            if (auto * sk = sk_for_user(uid)) {
                out = "Active: ";
                for (const auto & r : sk->list_skills("active")) out += r.name + " ";
                out += "\nCandidates: ";
                for (const auto & r : sk->list_skills("candidates")) out += r.name + " ";
                out += "\nRejected: ";
                for (const auto & r : sk->list_skills("rejected")) out += r.name + " ";
            }
        } else if (cmd == "/sleep") {
            if (S.sleep) { S.sleep->force_sleep(); out = "Sleep Mode enabled/resumed (state=" + std::string(to_string(S.sleep->state())) + ")"; }
        } else if (cmd == "/wake") {
            if (S.sleep) { S.sleep->force_wake(); out = "Sleep Mode paused/woken (state=" + std::string(to_string(S.sleep->state())) + ")"; }
        } else if (cmd == "/reflect") {
            if (S.sleep) { S.sleep->force_sleep(SleepState::Reflecting); out = "Scheduled Reflect cycle"; }
        } else if (cmd == "/ruminate") {
            out = bv->ruminate_scan(S.data_dir, S.experience, 2, ep_for_user(uid)).render();
        } else if (cmd == "/meditate") {
            out = bv->audit().render();
        } else if (cmd == "/dream") {
            if (S.sleep) { S.sleep->force_sleep(SleepState::Dreaming); out = "Scheduled Dream cycle"; }
        } else if (cmd == "/memory-stats") {
            const BrainStats st = bv->stats();
            std::ostringstream ss;
            ss << "notes=" << st.notes << " (verified=" << st.verified_notes << ", disputed=" << st.disputed_notes
               << ", principles=" << st.principles << ", hypotheses=" << st.hypotheses << ", archive=" << st.archive
               << ", reads=" << st.total_reads << ", frozen=" << (st.frozen ? "true" : "false") << ")";
            if (S.sleep) {
                const auto sl = S.sleep->telemetry();
                ss << " | sleep=" << to_string(sl.state) << " bg_tok=" << sl.bg_tokens_total << " preempts=" << sl.preemptions;
            }
            out = ss.str();
        } else {
            bad(res, 400, "unknown command: " + cmd);
            return;
        }
        res.set_content(json({{"command", cmd}, {"output", json::parse(clean(out))}}).dump(1), "application/json");
    });
    http.Get("/v1/ledger", [&](const httplib::Request & req, httplib::Response & res) {
        const std::string task = req.has_param("task_id") ? req.get_param_value("task_id") : std::string();
        json a = json::array();
        std::lock_guard<std::mutex> lk(S.ledger_mu);
        for (const std::string & id : S.ledger_order) {
            const json & l = S.ledgers[id];
            if (task.empty() || (l["task_id"].is_string() && l["task_id"].get<std::string>() == task)) a.push_back(l);
        }
        res.set_content(json({{"sessions", a}}).dump(), "application/json");
    });
    http.Get(R"(/v1/ledger/([a-z0-9]+))", [&](const httplib::Request & req, httplib::Response & res) {
        std::lock_guard<std::mutex> lk(S.ledger_mu);
        auto it = S.ledgers.find(req.matches[1]);
        if (it == S.ledgers.end()) return bad(res, 404, "no ledger record for that session");
        res.set_content(it->second.dump(), "application/json");
    });
    // The live view: every context (one per sequence) with what it is doing, and who owns it. /ui is the page that draws it.
    http.Get("/v1/live", [&](const httplib::Request &, httplib::Response & res) {
        const std::vector<LiveCtx> lc = sched.live();
        std::map<long, json> owner;                                  // ctx id -> who
        {
            std::lock_guard<std::mutex> lk(g_chat.mu);
            for (auto & kv : g_chat.sessions)
                if (kv.second->ctx >= 0) owner[(long) kv.second->ctx] = {{"kind", "chat"}, {"name", kv.first}, {"busy", kv.second->busy}, {"requests", kv.second->requests}};
        }
        {
            std::lock_guard<std::mutex> lk(S.mu);
            for (auto & kv : S.sessions) {
                Session & s = *kv.second;
                if (s.state != "running" || !s.rt) continue;
                try {
                    for (AgentId a : s.rt->agent_ids()) {
                        const AgentControlBlock b = s.rt->acb(a);
                        if (b.ctx >= 0) owner[(long) b.ctx] = {{"kind", "agent"}, {"name", kv.first}, {"agent", (long) a}, {"task", b.task_key}, {"agent_state", (int) b.state}};
                    }
                } catch (const std::exception &) {}
            }
        }
        json arr = json::array();
        for (const LiveCtx & l : lc) {
            json o = {{"id", (long) l.id}, {"seq", l.seq}, {"evaluated", l.evaluated}, {"pending", l.pending}, {"generated", l.generated}, {"max_tokens", l.max_tokens},
                      {"job", l.has_job}, {"admitted", l.admitted}, {"decoding", l.decoding}, {"paused", l.paused}, {"mem_wait", l.mem_wait}, {"mem_deferred", l.mem_deferred},
                      {"parked", l.parked}, {"prefix_wait", l.prefix_wait}, {"tail", std::getenv("HOUSHO_LIVE_HIDE_TEXT") && std::string(std::getenv("HOUSHO_LIVE_HIDE_TEXT")) == "1" ? std::string() : l.tail}, {"tier", l.tier}, {"job_age_s", l.job_age_s}, {"idle_s", l.idle_s}};
            auto it = owner.find((long) l.id);
            if (it != owner.end()) o["owner"] = it->second;
            arr.push_back(o);
        }
        int used;
        { std::lock_guard<std::mutex> lk(S.mu); used = S.used; }
        json out = {{"t", std::chrono::duration<double>(Clock::now() - S.t0).count()}, {"n_seq", eng.config().n_seq_max}, {"places", S.capacity}, {"places_used", used}, {"contexts", arr}};
        res.set_header("Cache-Control", "no-store");
        res.set_content(out.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    });
    http.Get("/ui", [&](const httplib::Request &, httplib::Response & res) { res.set_content(kLiveUi, "text/html; charset=utf-8"); });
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
        json out = json({{"trace_dropped", g_trace_dropped.load()}, {"uptime_s", std::chrono::duration<double>(Clock::now() - S.t0).count()}, {"sessions", n}, {"places_used", used},
                              {"places", S.capacity}, {"decode_tokens", st.decode_tokens}, {"prefill_tokens", st.prefill_tokens},
                              {"cached_tokens", st.cached_tokens}, {"forks", st.forks}, {"memory", json::parse(eng.memory_report(), nullptr, false)}, {"busy_s", st.busy_s}, {"steps", st.steps}, {"decode_steps", st.decode_steps}, {"decode_step_s", st.decode_step_s},
                              {"cells_unique", st.cells_unique}, {"kv_free_positions", st.kv_free}, {"kv_total_positions", S.kv_total}, {"mem_waits", st.mem_waits},
                              {"mem_waiting", st.mem_waiting}, {"mem_defers", st.mem_defers}, {"mem_deferred", st.mem_deferred}, {"batch_time_s", st.batch_time_s}, {"snapshot_hits", st.snapshot_hits}, {"live_contexts", st.live_contexts}, {"cells_logical", st.cells_logical}, {"energy_j", S.energy_j.load()},
                              {"gpu_temp_c", g.temperature_c}, {"gpu_power_w", g.power_mw / 1000.0}, {"gpu_util", g.util_percent},
                              {"gpu_mem_used", g.used}, {"gpu_process_used", g.process_used}, {"gpu_peak_process_used", gpu.peak_process_used()},
                              {"gpu_throttle", throttle_reason_names(g.throttle_reasons)}, {"sm_clock_mhz", g.sm_clock_mhz}, {"engine_memory", mem}});
        // Time split (Stats, scheduler.h): direct counters for a non-overlapping split of the wall time. Step kinds, host
        // times and idle are measured; the *_row_share_s keys are an attribution of step time by rows, not a measurement.
        out.update(json({
            {"prefill_rows", st.prefill_rows}, {"pure_decode_steps", st.pure_decode_steps}, {"pure_decode_step_s", st.pure_decode_step_s},
            {"mixed_steps", st.mixed_steps}, {"mixed_step_s", st.mixed_step_s}, {"mixed_decode_rows", st.mixed_decode_rows},
            {"prefill_only_steps", st.prefill_only_steps}, {"prefill_only_step_s", st.prefill_only_step_s},
            {"prefill_again_rows", st.prefill_again_rows}, {"prefill_again_row_share_s", st.prefill_again_row_share_s},
            {"prefill_new_row_share_s", st.prefill_new_row_share_s}, {"decode_row_share_s", st.decode_row_share_s},
            {"decode_rows_hist_buckets", json::array({"0", "1", "2-4", "5-8", "9-16", "17-32", "33+"})},
            {"decode_rows_hist_steps", std::vector<uint64_t>(st.rows_hist_steps, st.rows_hist_steps + Stats::kRowBuckets)},
            {"decode_rows_hist_s", std::vector<double>(st.rows_hist_s, st.rows_hist_s + Stats::kRowBuckets)},
            {"step_plan_s", st.step_plan_s}, {"rotate_s", st.rotate_s}, {"defrag_s", st.defrag_s}, {"relocation_s", st.relocation_s},
            {"post_step_s", st.post_step_s}, {"snapshot_copy_s", st.snapshot_copy_s}, {"cmd_s", st.cmd_s},
            {"idle_s", st.idle_s}, {"idle_no_job_s", st.idle_no_job_s}, {"idle_blocked_s", st.idle_blocked_s},
            {"idle_blocked_seat_s", st.idle_blocked_seat_s}, {"idle_blocked_kv_s", st.idle_blocked_kv_s}, {"idle_blocked_other_s", st.idle_blocked_other_s},
            {"idle_waits", st.idle_waits}, {"park_wait_s", st.park_wait_s}, {"park_wait_max_s", st.park_wait_max_s}, {"parks", st.parks}}));
        {   // waits per job: log-scale histograms; counts[0] is below edges[0], counts[i] is [edges[i-1], edges[i]), the last is edges.back() and more
            out["wait_hist_edges_s"] = std::vector<double>(WaitHist::edges(), WaitHist::edges() + WaitHist::kBuckets - 1);
            auto hist = [&](const char * name, const WaitHist & h) {
                const std::string k = name;
                out[k + "_hist"] = std::vector<uint64_t>(h.n, h.n + WaitHist::kBuckets);
                out[k + "_count"] = h.count;
                out[k + "_sum_s"] = h.sum_s;
                out[k + "_max_s"] = h.max_s;
            };
            hist("queue_wait", st.queue_wait);       // submit -> first batch that carried the job
            hist("park_wait", st.park_wait);         // one stay without a seat (recorded when the seat is given)
            hist("ttft", st.ttft);                   // submit -> first generated token
            out["wsjf_split_steps"] = st.wsjf_split_steps;
            out["wsjf_nfresh_transitions"] = st.wsjf_nfresh_transitions;
            out["wsjf_fb_transitions"] = st.wsjf_fb_transitions;
            out["wsjf_fb_hist"] = json::array({st.wsjf_fb_hist[0], st.wsjf_fb_hist[1], st.wsjf_fb_hist[2], st.wsjf_fb_hist[3]});
        }
        {   // Waits on transfers, from the engine's own timers (no synchronisation is added for them); they lie inside busy_s.
            //   kv_xfer_wait_s    KV pages: the calling thread blocked until a GPU page came free (host_wait_s) plus the
            //                     compute stream waiting for a copy to the GPU that a step needed (compute_stall_s)
            //   state_xfer_wait_s recurrent states: only counted with HOUSHO_STATE_XFER_SYNC=1 (state_sync_wait_s). In the
            //                     default asynchronous mode the compute stream waits on a GPU event and no clock sees it.
            const json x = json::parse(eng.transfer_report(), nullptr, false);
            if (x.is_object() && !x.empty()) {
                out["transfer"] = x;
                out["kv_xfer_wait_s"] = x.value("host_wait_s", 0.0) + x.value("compute_stall_s", 0.0);
                out["state_xfer_wait_s"] = x.value("state_sync_wait_s", 0.0);
                out["xfer_stream_s"] = x.value("xfer_s", 0.0);       // time the transfer stream spent copying (overlaps computation)
            }
        }
        // model family and what follows from it
        out["architecture"] = eng.architecture();
        out["chat_format"] = eng.chat().family();
        out["default_sampling"] = {{"temperature", eng.default_sampling().temperature}, {"top_p", eng.default_sampling().top_p}, {"top_k", eng.default_sampling().top_k}};
        out["default_context_budget"] = default_context_budget(eng.chat().family(), eng.n_ctx_seq());   // agent sessions that name none
        out["default_reasoning"] = std::string(eng.chat().family()) == "chatml" ? "low" : "xhigh";
        out["state_seats"] = eng.state_seats();                  // 0: no recurrent state is moved between GPU and host
        out["seat_state_evictions"] = st.seat_state_evictions;
        out["idle_state_evictions"] = st.idle_state_evictions;
        out["snapshot_misses"] = st.snapshot_misses;
        out["prefix_waits"] = st.prefix_waits;
        out["prefix_wait_hits"] = st.prefix_wait_hits;
        out["prefix_wait_takeovers"] = st.prefix_wait_takeovers;
        {
            static const char * const tn[] = {"running", "ready", "blocked", "dormant", "finished"};
            json now = json::object(), tr = json::object();
            for (int i = 0; i < 4; ++i) now[tn[i]] = st.tier_now[i];
            now["finished"] = st.tier_finished;
            for (int a = 0; a < 5; ++a)
                for (int b = 0; b < 5; ++b)
                    if (st.tier_transitions[a][b]) tr[std::string(tn[a]) + "_to_" + tn[b]] = st.tier_transitions[a][b];
            out["agent_tiers"] = {{"now", now}, {"transitions", tr}, {"evictions_dormant", st.tier_evictions_dormant}, {"evictions_blocked", st.tier_evictions_blocked},
                                  {"evictions_forced", st.tier_evictions_forced}, {"kept_soon", st.tier_kept_soon}, {"kept_fresh", st.tier_kept_fresh}, {"restores", st.tier_restores},
                                  {"restores_within_5s", st.tier_restores_soon}, {"mem_wait_max_s", st.tier_mem_wait_max_s}};
        }
        out["prefix_wait_timeouts"] = st.prefix_wait_timeouts;
        out["prefix_wait_unshared"] = st.prefix_wait_unshared;
        out["prefix_wait_park_failed"] = st.prefix_wait_park_failed;
        out["prefix_wait_s"] = st.prefix_wait_s;
        out["prefix_wait_max_s"] = st.prefix_wait_max_s;
        out["prefix_wait_mean_s"] = st.prefix_wait_ended ? st.prefix_wait_s / (double) st.prefix_wait_ended : 0.0;
        out["snapshot_evictions"] = st.snapshot_evictions;
        out["sampled_from_candidates"] = st.sampled_candidates;  // sampled tokens whose candidates were computed on the GPU
        out["sampled_from_full_row"] = st.sampled_full_row;      // ... and those for which the whole row of logits was read back
        out["chat"] = chat_stats();
        {   // Parts of the host and host/GPU boundary time (counters only; flat keys, so differences of two reads work).
            //   time_parts_json (Stats, scheduler.h): post_step_s = post_account_s + post_history_s + token_choice_s +
            //     token_deliver_s + post_rest_s; token_deliver_s = deliver_logits_s + capture_s + deliver_sample_s +
            //     callback_s + finish_s + token_process_s; step_plan_s = rotate_s + defrag_s + plan_rest_s.
            //   io_report (engine.h): engine_enqueue_s, engine_readback_s, the kv/state waits and the graph times are
            //     SUBSETS of busy_s; candidates_readback_s and logits_readback_s are inside post_step_s (inside
            //     choice_candidates_s, and choice_logits_s + deliver_logits_s).
            for (const std::string & rep : {time_parts_json(st), eng.io_report()}) {
                const json x = json::parse(rep, nullptr, false);
                if (x.is_object()) out.update(x);
            }
        }
        res.set_content(out.dump(), "application/json");
    });
    http.Post("/v1/chat/cancel", [&](const httplib::Request & req, httplib::Response & res) {
        const json o = json::parse(req.body, nullptr, false);
        if (o.is_discarded() || !o.contains("session_id") || !o["session_id"].is_string()) return bad(res, 400, "body must be JSON with session_id");
        if (!chat_cancel(S, o["session_id"].get<std::string>())) return bad(res, 404, "no generation is running in that chat session");
        res.set_content("{}", "application/json");
    });
    http.Delete(R"(/v1/chat/sessions/([A-Za-z0-9_.:-]+))", [&](const httplib::Request & req, httplib::Response & res) {
        if (!chat_close(S, req.matches[1])) return bad(res, 404, "no such chat session");
        res.set_content("{}", "application/json");
    });
    // a chat session closed the way the reference client does it (ids of agent sessions match the route above this one)
    http.Delete(R"(/v1/sessions/([A-Za-z0-9_.:-]+))", [&](const httplib::Request & req, httplib::Response & res) {
        if (!chat_close(S, req.matches[1])) return bad(res, 404, "no such session");
        res.set_content("{}", "application/json");
    });
    http.Get("/v1/models", [&](const httplib::Request &, httplib::Response & res) {
        res.set_content(json({{"object", "list"}, {"data", json::array({{{"id", "housho"}, {"object", "model"}}})}}).dump(), "application/json");
    });
    // Plain chat completion: ChatML rendering of the messages, one context per request. No tools, no streaming.
    http.Post("/v1/chat/completions", [&](const httplib::Request & req, httplib::Response & res) {
        // another family than the old model's: its own endpoint (serve_chat.inc); what follows is the old model's, unchanged
        if (std::string(eng.chat().family()) != "chatml") return chat_completion(S, req, res);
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
    if (sleep_ctrl) sleep_ctrl->stop();
    S.stop = true;
    S.cv.notify_all();
    energy.join();
    ledger.join();
    return 0;
}
static json btf_evals_json(const AgentResult & r) {
    json a = json::array();
    for (const auto & e : r.btf_evals)
        a.push_back({{"fork", e.fork}, {"rung", e.rung}, {"branch", e.branch}, {"generated", e.generated}, {"checks", e.checks}, {"checks_passed", e.checks_passed},
                     {"last_check_exit", e.last_check_exit}, {"changes", e.changes}, {"files_seen", e.files_seen}, {"same_error", e.same_error}, {"score", e.score}, {"rule_score", e.rule_score}, {"decision", e.decision},
                     {"method", e.method}, {"status", e.status}, {"evidence", e.evidence}, {"remaining", e.remaining}, {"facts", e.facts}, {"refuted", e.refuted}, {"more", e.more},
                     {"eval_generated", e.eval_generated}, {"eval_prefill", e.eval_prefill}, {"eval_queue_s", e.eval_queue_s}, {"eval_first_token_s", e.eval_first_token_s}, {"eval_decode_s", e.eval_decode_s},
                     {"kept", e.kept}, {"rule_kept", e.rule_kept}, {"text", json::parse(clean(e.text))}});
    return a;
}
static json btf_branches_json(const AgentResult & r) {
    auto jl = [](const std::vector<std::string> & v) { json a = json::array(); for (const auto & x : v) a.push_back(json::parse(json(x).dump(-1, ' ', false, json::error_handler_t::replace))); return a; };
    json a = json::array();
    for (const auto & b : r.btf_branch_log)
        a.push_back({{"fork", b.fork}, {"branch", b.branch}, {"hypothesis", b.hypothesis}, {"check", b.check}, {"status", b.status}, {"verdict", b.verdict}, {"report", b.report},
                     {"generated", b.generated}, {"prompt_evaluated", b.prompt_evaluated}, {"inherited", b.inherited}, {"rungs", b.rungs}, {"outcome", b.outcome},
                     {"sandbox", b.sandbox}, {"facts", jl(b.facts)}, {"refuted", jl(b.refuted)}, {"failed", jl(b.failed)}, {"reproduce", jl(b.reproduce)}, {"next", jl(b.next)},
                     {"changes", json::parse(b.changes_json.empty() ? "[]" : b.changes_json, nullptr, false)}, {"checks", json::parse(b.checks_json.empty() ? "[]" : b.checks_json, nullptr, false)},
                     {"patch_bytes", b.patch_bytes}, {"artifact_dir", b.artifact_dir}, {"report_addr", b.report_addr}, {"diff_addr", b.diff_addr}, {"checks_addr", b.checks_addr}});
    return a;
}

