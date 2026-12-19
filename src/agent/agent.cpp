#include "housho/agent.h"

#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace housho {

namespace fs = std::filesystem;

// ---------------------------------------------------------------------------------------------------------------
// small helpers
// ---------------------------------------------------------------------------------------------------------------

static std::string json_escape(const std::string & s) {
    std::string o;
    for (unsigned char c : s) {
        switch (c) {
            case '"':  o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\t': o += "\\t"; break;
            case '\r': o += "\\r"; break;
            default:
                if (c < 0x20) { char b[8]; snprintf(b, sizeof(b), "\\u%04x", c); o += b; }
                else o += (char) c;
        }
    }
    return o;
}

static std::string trim(const std::string & s) {
    size_t a = 0, b = s.size();
    while (a < b && isspace((unsigned char) s[a])) a++;
    while (b > a && isspace((unsigned char) s[b - 1])) b--;
    return s.substr(a, b - a);
}

static std::string arg(const ToolArgs & a, const std::string & k, const std::string & def = "") {
    auto it = a.find(k);
    return it == a.end() ? def : it->second;
}

static std::string cut(const std::string & s, size_t n) {
    if (s.size() <= n) return s;
    return s.substr(0, n * 2 / 3) + "\n[... " + std::to_string(s.size() - n) + " characters omitted ...]\n" + s.substr(s.size() - n / 3);
}

struct Call {
    std::string name;
    ToolArgs args;
};

// <tool_call>\n<function=name>\n<parameter=p>\nvalue\n</parameter>\n</function>\n</tool_call>
static std::vector<Call> parse_calls(const std::string & text) {
    std::vector<Call> out;
    size_t pos = 0;
    for (;;) {
        const size_t f = text.find("<function=", pos);
        if (f == std::string::npos) break;
        const size_t gt = text.find('>', f);
        if (gt == std::string::npos) break;
        size_t end = text.find("</function>", gt);
        if (end == std::string::npos) end = text.size();          // cut off by the token limit: take what is there
        Call c;
        c.name = trim(text.substr(f + 10, gt - f - 10));
        size_t p = gt;
        for (;;) {
            const size_t ps = text.find("<parameter=", p);
            if (ps == std::string::npos || ps >= end) break;
            const size_t pg = text.find('>', ps);
            if (pg == std::string::npos) break;
            size_t pe = text.find("</parameter>", pg);
            if (pe == std::string::npos || pe > end) pe = end;
            std::string v = text.substr(pg + 1, pe - pg - 1);
            if (!v.empty() && v.front() == '\n') v.erase(0, 1);
            if (!v.empty() && v.back() == '\n') v.pop_back();
            c.args[trim(text.substr(ps + 11, pg - ps - 11))] = v;
            p = pe + 1;
        }
        out.push_back(std::move(c));
        pos = end + 1;
    }
    return out;
}

static double since(Clock::time_point t) { return seconds_since(t); }

// ---------------------------------------------------------------------------------------------------------------
// address predictor
// ---------------------------------------------------------------------------------------------------------------

static std::vector<std::string> predictor_keys(const std::string & q) {
    std::vector<std::string> t = MemoryStore::terms(q);
    std::vector<std::string> keys = t;
    for (size_t i = 0; i + 1 < t.size(); ++i) keys.push_back(t[i] + " " + t[i + 1]);
    std::sort(keys.begin(), keys.end());
    keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
    return keys;
}

void AddressPredictor::observe(const std::string & query, Addr addr) {
    std::lock_guard<std::mutex> lk(mu_);
    for (const std::string & k : predictor_keys(query)) table_[k][addr] += 1.0f;
}

std::vector<std::pair<Addr, float>> AddressPredictor::predict(const std::string & query, int k) const {
    std::lock_guard<std::mutex> lk(mu_);
    std::map<Addr, float> score;
    for (const std::string & key : predictor_keys(query)) {
        auto it = table_.find(key);
        if (it == table_.end()) continue;
        const float w = (key.find(' ') != std::string::npos ? 2.0f : 1.0f) / (1.0f + std::log((float) it->second.size()));
        for (const auto & kv : it->second) score[kv.first] += w * kv.second;
    }
    std::vector<std::pair<Addr, float>> out(score.begin(), score.end());
    std::sort(out.begin(), out.end(), [](const auto & a, const auto & b) { return a.second > b.second; });
    if ((int) out.size() > k) out.resize(k);
    return out;
}

size_t AddressPredictor::keys() const {
    std::lock_guard<std::mutex> lk(mu_);
    return table_.size();
}

// ---------------------------------------------------------------------------------------------------------------
// runtime
// ---------------------------------------------------------------------------------------------------------------

Runtime::Runtime(Scheduler & sched, MemoryStore & mem, const RuntimeConfig & cfg) : sched_(sched), mem_(mem), cfg_(cfg) {
    if (!cfg_.workspace.empty()) {
        fs::create_directories(cfg_.workspace);
        cfg_.workspace = fs::canonical(cfg_.workspace).string();
    }
    builtin_tools();
}

Runtime::~Runtime() {
    std::vector<Agent *> all;
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto & kv : agents_) all.push_back(kv.second.get());
    }
    for (Agent * a : all) {
        a->cancel_ = true;
        std::lock_guard<std::mutex> lk(a->inbox_mu_);
        a->cv_.notify_all();
    }
    for (Agent * a : all) if (a->th_.joinable()) a->th_.join();
    if (!container_.empty()) {
        const std::string cmd = "docker kill " + container_ + " >/dev/null 2>&1";
        if (system(cmd.c_str()) != 0) fprintf(stderr, "housho: could not stop sandbox %s\n", container_.c_str());
    }
}

void Runtime::add_tool(Tool t) { tools_.push_back(std::move(t)); }

const Tool * Runtime::find_tool(const std::string & name, const AgentConfig & cfg) const {
    for (const Tool & t : tools_) {
        if (t.name != name) continue;
        if (!cfg.memory_tools && t.name.rfind("mem_", 0) == 0) return nullptr;
        if (!cfg.can_spawn && (t.name == "delegate" || t.name == "spawn_agent" || t.name == "join_agent")) return nullptr;
        if (cfg_.sandbox_image.empty() && t.name == "run") return nullptr;
        return &t;
    }
    return nullptr;
}

std::string Runtime::system_prompt(const AgentConfig & cfg) const {
    std::string s = "<|im_start|>system\n";
    if (cfg.reasoning == "low") {
        s += "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.\n\n";
    } else if (cfg.reasoning == "xhigh") {
        s += "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.\n\n";
    }
    s += "# Tools\n\nYou have access to the following functions:\n\n<tools>";
    for (const Tool & t : tools_) {
        if (!find_tool(t.name, cfg)) continue;
        std::string props, req;
        for (const ToolParam & p : t.params) {
            props += (props.empty() ? "" : ", ") + ("\"" + p.name + "\": {\"type\": \"" + p.type + "\", \"description\": \"" + json_escape(p.description) + "\"}");
            if (p.required) req += (req.empty() ? "" : ", ") + ("\"" + p.name + "\"");
        }
        s += "\n{\"type\": \"function\", \"function\": {\"name\": \"" + t.name + "\", \"description\": \"" + json_escape(t.description) +
             "\", \"parameters\": {\"type\": \"object\", \"properties\": {" + props + "}, \"required\": [" + req + "]}}}";
    }
    s += "\n</tools>";
    s += "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n"
         "<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\n"
         "that can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n"
         "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
         "- Required parameters MUST be specified\n"
         "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
         "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n"
         "</IMPORTANT>";
    s += "\n\nYou are an autonomous software engineering agent. Work in the workspace with the tools until the task is done, "
         "then reply with a short final report and no tool call. Paths are relative to the workspace root.";
    if (cfg.memory_tools) {
        s += "\nYour active context is limited and is compacted from time to time. Everything you have seen or written is "
             "archived in persistent memory under stable addresses (#N). When you need an earlier requirement, decision, "
             "file change or error, search memory (mem_search), read the hits (mem_read), walk around them (mem_prev, "
             "mem_next, mem_trace) and search again with what you learned. Record decisions with mem_write and pin what "
             "you must not lose with mem_pin. A search hit is a pointer, not a fact: read the segment before relying on it.";
    } else {
        s += "\nYour active context is limited and is compacted from time to time. Keep what you must not lose in your notes (set_notes).";
    }
    if (!cfg.role.empty()) s += "\n\n" + cfg.role;
    s += "<|im_end|>\n";
    return s;
}

std::string Runtime::resolve(const std::string & path) const {
    if (cfg_.workspace.empty()) return "";
    fs::path p = fs::path(path).is_absolute() ? fs::path(path) : fs::path(cfg_.workspace) / path;
    p = p.lexically_normal();
    const std::string s = p.string();
    if (s != cfg_.workspace && s.rfind(cfg_.workspace + "/", 0) != 0) return "";
    // a symlink inside the workspace must not lead out of it
    std::error_code ec;
    fs::path probe = p;
    while (!probe.empty() && !fs::exists(probe, ec)) probe = probe.parent_path();
    if (!probe.empty()) {
        const std::string real = fs::canonical(probe, ec).string();
        if (ec || (real != cfg_.workspace && real.rfind(cfg_.workspace + "/", 0) != 0)) return "";
    }
    return s;
}

static std::pair<int, std::string> exec_capture(const std::vector<std::string> & argv) {
    int pipefd[2];
    if (pipe(pipefd) != 0) return {-1, "pipe failed"};
    const pid_t pid = fork();
    if (pid < 0) return {-1, "fork failed"};
    if (pid == 0) {
        dup2(pipefd[1], 1);
        dup2(pipefd[1], 2);
        close(pipefd[0]);
        close(pipefd[1]);
        std::vector<char *> av;
        for (const std::string & a : argv) av.push_back(const_cast<char *>(a.c_str()));
        av.push_back(nullptr);
        execvp(av[0], av.data());
        _exit(127);
    }
    close(pipefd[1]);
    std::string out;
    char buf[4096];
    ssize_t n;
    while ((n = read(pipefd[0], buf, sizeof(buf))) > 0) {
        if (out.size() < (1u << 22)) out.append(buf, (size_t) n);
    }
    close(pipefd[0]);
    int status = 0;
    waitpid(pid, &status, 0);
    return {WIFEXITED(status) ? WEXITSTATUS(status) : -1, out};
}

// Commands written by the model never run on the host: they run in a container without network, with the
// workspace as its only writable mount.
std::pair<int, std::string> Runtime::shell(const std::string & command, int timeout_s) {
    if (cfg_.sandbox_image.empty() || cfg_.workspace.empty()) return {-1, "run is disabled: no sandbox image configured"};
    {
        std::lock_guard<std::mutex> lk(sandbox_mu_);
        if (container_.empty()) {
            const std::string name = "housho-" + std::to_string(getpid()) + "-" + std::to_string((long) Clock::now().time_since_epoch().count() % 100000);
            auto r = exec_capture({"docker", "run", "-d", "--rm", "--name", name, "--network", "none", "--cap-drop", "ALL",
                                   "--security-opt", "no-new-privileges", "--memory", "8g", "--cpus", "8", "--pids-limit", "1024",
                                   "--user", std::to_string(getuid()) + ":" + std::to_string(getgid()), "-e", "HOME=/tmp",
                                   "--tmpfs", "/tmp:exec", "-v", cfg_.workspace + ":/work", "-w", "/work", cfg_.sandbox_image, "sleep", "infinity"});
            if (r.first != 0) return {-1, "cannot start sandbox: " + r.second};
            container_ = name;
        }
    }
    timeout_s = std::max(1, std::min(timeout_s, 900));
    return exec_capture({"docker", "exec", container_, "timeout", "-s", "KILL", std::to_string(timeout_s), "bash", "-lc", command});
}

AgentId Runtime::spawn(AgentId parent, const std::string & task, const AgentConfig & cfg) {
    const AgentId id = next_id_.fetch_add(1);
    Agent * a = new Agent(*this, id, parent, cfg);
    a->fut_ = a->done_.get_future().share();
    CtxId fork_from = -1;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = agents_.find(parent);
        if (it != agents_.end()) {
            a->pins_ = it->second->pins_;                        // MEM_FORK: the child sees what the parent pinned
            if (cfg.fork_parent) fork_from = it->second->ctx_;
            it->second->res_.subagents++;
        }
        agents_[id].reset(a);
    }
    a->th_ = std::thread([a, task, fork_from] { a->run(task, fork_from); });
    return id;
}

AgentResult Runtime::join(AgentId id) {
    std::shared_future<AgentResult> f;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = agents_.find(id);
        if (it == agents_.end()) {
            AgentResult r;
            r.status = "error: unknown agent";
            return r;
        }
        f = it->second->fut_;
    }
    return f.get();
}

AgentResult Runtime::ask(AgentId id, const std::string & text) {
    std::shared_future<AgentResult> f;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = agents_.find(id);
        if (it == agents_.end()) {
            AgentResult r;
            r.status = "error: unknown agent";
            return r;
        }
        Agent & a = *it->second;
        a.fut_.wait();                                           // the previous request must have been answered
        std::lock_guard<std::mutex> lk2(a.inbox_mu_);
        a.done_ = std::promise<AgentResult>();
        a.fut_ = a.done_.get_future().share();
        a.next_task_ = text;
        a.has_next_ = true;
        f = a.fut_;
        a.cv_.notify_all();
    }
    return f.get();
}

void Runtime::close(AgentId id) {
    Agent * a = nullptr;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = agents_.find(id);
        if (it == agents_.end()) return;
        a = it->second.get();
        std::lock_guard<std::mutex> lk2(a->inbox_mu_);
        a->closing_ = true;
        a->cv_.notify_all();
    }
    if (a->th_.joinable()) a->th_.join();
}

void Runtime::cancel(AgentId id) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = agents_.find(id);
    if (it != agents_.end()) {
        it->second->cancel_ = true;
        if (it->second->ctx_ >= 0) sched_.cancel(it->second->ctx_);
        std::lock_guard<std::mutex> lk2(it->second->inbox_mu_);
        it->second->cv_.notify_all();
    }
}

void Runtime::send(AgentId to, AgentId from, const std::string & text) {
    mem_.write(Kind::AgentMessage, from, 0, 0, "to agent " + std::to_string(to) + ": " + text);
    std::lock_guard<std::mutex> lk(mu_);
    auto it = agents_.find(to);
    if (it == agents_.end()) return;
    std::lock_guard<std::mutex> lk2(it->second->inbox_mu_);
    it->second->inbox_ += "\n[message from agent " + std::to_string(from) + "]\n" + text + "\n";
}

// ---------------------------------------------------------------------------------------------------------------
// agent loop
// ---------------------------------------------------------------------------------------------------------------

static std::string gen_prompt(const AgentConfig & cfg) {
    return cfg.reasoning == "off" ? "<|im_start|>assistant\n<think>\n\n</think>\n\n" : "<|im_start|>assistant\n<think>\n";
}

static std::string describe(const Segment & s, size_t chars) {
    std::string t = s.text.size() > chars ? s.text.substr(0, chars) + " ..." : s.text;
    return "#" + std::to_string(s.addr) + " [" + to_string(s.kind) + ", agent " + std::to_string(s.agent) + "]\n" + t;
}

// Start a new context: shared prefix (snapshot hit), working memory, the most recent turns as text.
void Agent::compact(const std::string & task) {
    Engine & eng = rt_.sched().engine();
    std::string body = "[Your context was compacted. ";
    body += cfg_.memory_tools ? "Earlier turns are archived in memory: use mem_search and mem_read to recover details.]"
                              : "Earlier turns are gone except for what is below.]";
    body += "\n\n# Objective\n" + task;
    if (!notes_.empty()) body += "\n\n# Your notes\n" + notes_;
    if (!pins_.empty()) {
        body += "\n\n# Pinned memory";
        for (Addr a : pins_) {
            Segment s;
            if (rt_.mem().read(a, &s)) body += "\n" + describe(s, 1500);
        }
    }
    // newest turns that fit, oldest first
    int budget = cfg_.keep_recent;
    size_t first = turns_.size();
    while (first > 0 && budget - turns_[first - 1].second >= 0) {
        budget -= turns_[first - 1].second;
        first--;
    }
    if (first < turns_.size()) {
        body += "\n\n# Most recent activity (oldest first)";
        for (size_t i = first; i < turns_.size(); ++i) {
            Segment s;
            if (rt_.mem().read(turns_[i].first, &s)) body += "\n" + describe(s, 6000);
        }
    }
    body += "\n\nContinue the task from here.";
    const CtxId old = ctx_;
    ctx_ = rt_.sched().create();
    rt_.sched().release(old);
    const std::string sys = rt_.system_prompt(cfg_);
    std::vector<Token> prompt = eng.tokenize(sys);
    const int n_sys = (int) prompt.size();
    const std::vector<Token> rest = eng.tokenize("<|im_start|>user\n" + body + "<|im_end|>\n");
    prompt.insert(prompt.end(), rest.begin(), rest.end());
    GenParams p;
    p.max_tokens = 0;
    p.cache_prefix = n_sys;
    p.priority = cfg_.priority;
    const GenResult r = rt_.sched().generate(ctx_, prompt, p).get();
    res_.prompt_tokens += r.n_prompt;
    res_.cached_tokens += r.n_prompt_cached;
    res_.compactions++;
}

void Agent::run(const std::string & first_task, CtxId fork_from) {
    const auto t0 = Clock::now();
    std::string task = first_task;                               // the request being worked on
    int turns_this = 0;
    bool delivered = false;
    auto deliver = [&] {
        res_.wall_s = since(t0);
        if (!delivered) done_.set_value(res_);
        delivered = true;
    };
    // persistent agents: hand over the answer, then sleep until the next request
    auto next_request = [&]() -> bool {
        if (!cfg_.persistent) return false;
        deliver();
        std::unique_lock<std::mutex> lk(inbox_mu_);
        cv_.wait(lk, [&] { return has_next_ || closing_ || cancel_.load(); });
        if (!has_next_) return false;
        task = next_task_;
        has_next_ = false;
        delivered = false;
        turns_this = 0;
        return true;
    };
    Engine & eng = rt_.sched().engine();
    Scheduler & sch = rt_.sched();
    MemoryStore & mem = rt_.mem();

    std::string pending;
    int n_sys = 0;
    std::vector<Token> head;
    if (fork_from >= 0) {
        ctx_ = sch.create(fork_from);
        pending = "<|im_end|>\n<|im_start|>user\n[You are now a subagent of that conversation. Do only the following and report back.]\n" + task + "<|im_end|>\n";
    } else {
        ctx_ = sch.create();
        head = eng.tokenize(rt_.system_prompt(cfg_));
        n_sys = (int) head.size();
        std::string brief = task;
        if (parent_ > 0 && cfg_.memory_tools) {
            brief += "\n\n[You are a subagent of agent " + std::to_string(parent_) + ". Its timeline ends at memory address #" +
                     std::to_string(mem.last_of(parent_)) + "; read backwards from there with mem_read and mem_prev if you need its context.]";
        }
        pending = "<|im_start|>user\n" + brief + "<|im_end|>\n";
    }
    Addr last = mem.write(Kind::User, id_, 0, parent_ > 0 ? mem.last_of(parent_) : 0, task);
    turns_.push_back({last, (int) (task.size() / 3) + 8});

    std::string sep;          // what closes the previous assistant turn before the next message
    for (;;) {
        if (cancel_) { res_.status = "cancelled"; break; }
        if (turns_this >= cfg_.max_turns) {
            res_.status = "max_turns";
            if (!next_request()) break;
            last = mem.write(Kind::User, id_, 0, last, task);
            turns_.push_back({last, (int) (task.size() / 3) + 8});
            pending += "<|im_start|>user\n" + task + "<|im_end|>\n";
        }

        std::vector<Token> prompt = head;
        head.clear();
        const std::vector<Token> more = eng.tokenize(sep + pending + gen_prompt(cfg_));
        prompt.insert(prompt.end(), more.begin(), more.end());
        GenParams p;
        p.max_tokens = cfg_.max_tokens;
        p.temperature = cfg_.temperature;
        p.seed = (uint64_t) id_ * 7919 + res_.turns;
        p.priority = cfg_.priority;
        p.cache_prefix = n_sys;
        n_sys = 0;
        const auto tl = Clock::now();
        const GenResult r = sch.generate(ctx_, prompt, p).get();
        res_.llm_s += since(tl);
        res_.turns++;
        turns_this++;
        res_.generated_tokens += (long) r.tokens.size();
        res_.prompt_tokens += r.n_prompt;
        res_.cached_tokens += r.n_prompt_cached;
        if (r.reason == StopReason::Error) { res_.status = "error: " + r.error; break; }
        if (r.reason == StopReason::Cancelled) { res_.status = "cancelled"; break; }
        const bool closed = r.reason == StopReason::Eog;
        sep = closed ? "\n" : "<|im_end|>\n";

        std::vector<Token> toks = r.tokens;
        if (closed && !toks.empty()) toks.pop_back();
        const std::string full = eng.detokenize(toks);
        const size_t th = full.find("</think>");
        const std::string content = trim(th == std::string::npos ? full : full.substr(th + 8));
        last = mem.write(Kind::Assistant, id_, 0, last, content.empty() ? full : content);
        turns_.push_back({last, (int) r.tokens.size()});

        const std::vector<Call> calls = parse_calls(content);
        std::string inbox;
        {
            std::lock_guard<std::mutex> lk(inbox_mu_);
            inbox.swap(inbox_);
        }
        if (calls.empty() && inbox.empty()) {
            res_.text = content;
            res_.status = closed ? "done" : "done (turn hit the token limit)";
            if (!next_request()) break;
            last = mem.write(Kind::User, id_, 0, last, task);
            turns_.push_back({last, (int) (task.size() / 3) + 8});
            pending = "<|im_start|>user\n" + task + "<|im_end|>\n";
            continue;
        }

        std::string responses;
        for (const Call & c : calls) {
            std::string shown;
            for (const auto & kv : c.args) shown += "\n  " + kv.first + ": " + (kv.second.size() > 400 ? kv.second.substr(0, 400) + " ..." : kv.second);
            const Addr a_call = mem.write(Kind::ToolCall, id_, 0, last, c.name + shown);
            const Tool * tool = rt_.find_tool(c.name, cfg_);
            const auto tt = Clock::now();
            std::string out;
            std::string missing;
            if (tool) {
                for (const ToolParam & tp : tool->params) {
                    if (tp.required && !c.args.count(tp.name)) missing += (missing.empty() ? "" : ", ") + tp.name;
                }
            }
            if (!tool) {
                out = "error: unknown tool '" + c.name + "'";
            } else if (!missing.empty()) {
                std::string got;
                for (const auto & kv : c.args) got += (got.empty() ? "" : ", ") + kv.first;
                out = "error: " + c.name + " needs the parameter(s) " + missing + "; this call had: " + (got.empty() ? "none" : got);
            } else {
                try {
                    out = tool->fn(c.args, *this);
                } catch (const std::exception & e) {
                    out = std::string("error: ") + e.what();
                }
            }
            const double dt = since(tt);
            if (c.name.rfind("mem_", 0) == 0) { res_.mem_s += dt; res_.mem_calls++; } else { res_.tool_s += dt; }
            res_.tool_calls++;
            const bool is_test = c.name == "run" && (out.find("passed") != std::string::npos || out.find("failed") != std::string::npos || out.find("FAILED") != std::string::npos);
            const Kind kind = out.rfind("error:", 0) == 0 ? Kind::Error : c.name == "write_file" || c.name == "edit_file" ? Kind::FileChange : is_test ? Kind::TestResult : Kind::ToolResult;
            // memory tool output is a view of the archive: do not archive it again
            Addr a_res = 0;
            if (c.name.rfind("mem_", 0) != 0) {
                a_res = mem.write(kind, id_, 0, a_call, c.name == "write_file" ? "wrote " + arg(c.args, "path") + "\n" + arg(c.args, "content") : out);
                turns_.push_back({a_res, (int) (std::min<size_t>(out.size(), (size_t) cfg_.tool_output_chars) / 3) + 16});
            }
            if ((int) out.size() > cfg_.tool_output_chars) {
                out = cut(out, (size_t) cfg_.tool_output_chars);
                if (a_res && cfg_.memory_tools) out += "\n[full output archived at #" + std::to_string(a_res) + "]";
            }
            responses += "\n<tool_response>\n" + out + "\n</tool_response>";
        }
        if (!inbox.empty()) responses += (responses.empty() ? "\n" : "\n\n") + trim(inbox);
        pending = "<|im_start|>user" + responses + "<|im_end|>\n";

        if (cfg_.context_budget > 0 && sch.length(ctx_) + (int) (pending.size() / 3) > cfg_.context_budget) {
            // the pending tool responses are already archived as turns: the compacted context shows them as recent activity
            compact(task);
            pending.clear();
            sep.clear();
        }
    }
    if (ctx_ >= 0) sch.release(ctx_);
    mem.write(Kind::Note, id_, 0, last, "agent " + std::to_string(id_) + " finished: " + res_.status + "\n" + res_.text);
    deliver();
}

// ---------------------------------------------------------------------------------------------------------------
// built-in tools
// ---------------------------------------------------------------------------------------------------------------

void Runtime::builtin_tools() {
    add_tool({"read_file", "Read a text file from the workspace.",
              {{"path", "string", "File path"}, {"offset", "integer", "First line to return (1-based), default 1", false},
               {"limit", "integer", "Maximum number of lines, default 400", false}},
              [this](const ToolArgs & a, Agent &) -> std::string {
                  const std::string p = resolve(arg(a, "path"));
                  if (p.empty()) return "error: path is outside the workspace";
                  std::ifstream f(p);
                  if (!f) return "error: cannot open " + arg(a, "path");
                  const int off = std::max(1, atoi(arg(a, "offset", "1").c_str())), lim = std::max(1, atoi(arg(a, "limit", "400").c_str()));
                  std::string line, out;
                  int n = 0;
                  while (std::getline(f, line)) {
                      n++;
                      if (n >= off && n < off + lim) out += line + "\n";
                  }
                  if (n >= off + lim) out += "[" + std::to_string(n - off - lim + 1) + " more lines]\n";
                  return out.empty() ? "(empty file)" : out;
              }});
    add_tool({"write_file", "Create or overwrite a text file in the workspace with the given content.",
              {{"path", "string", "File path"}, {"content", "string", "Full new content of the file"}},
              [this](const ToolArgs & a, Agent &) -> std::string {
                  const std::string p = resolve(arg(a, "path"));
                  if (p.empty()) return "error: path is outside the workspace";
                  std::error_code ec;
                  fs::create_directories(fs::path(p).parent_path(), ec);
                  std::ofstream f(p, std::ios::binary);
                  if (!f) return "error: cannot write " + arg(a, "path");
                  const std::string c = arg(a, "content");
                  f << c;
                  if (!c.empty() && c.back() != '\n') f << "\n";
                  return "wrote " + arg(a, "path") + " (" + std::to_string(c.size()) + " bytes)";
              }});
    add_tool({"edit_file", "Replace one exact occurrence of old_text with new_text in a file.",
              {{"path", "string", "File path"}, {"old_text", "string", "Exact text to replace; must occur once"}, {"new_text", "string", "Replacement"}},
              [this](const ToolArgs & a, Agent &) -> std::string {
                  const std::string p = resolve(arg(a, "path"));
                  if (p.empty()) return "error: path is outside the workspace";
                  std::ifstream f(p, std::ios::binary);
                  if (!f) return "error: cannot open " + arg(a, "path");
                  std::stringstream ss;
                  ss << f.rdbuf();
                  std::string s = ss.str();
                  const std::string o = arg(a, "old_text");
                  const size_t at = s.find(o);
                  if (o.empty() || at == std::string::npos) return "error: old_text not found in " + arg(a, "path");
                  if (s.find(o, at + 1) != std::string::npos) return "error: old_text occurs more than once; include more context";
                  s.replace(at, o.size(), arg(a, "new_text"));
                  std::ofstream g(p, std::ios::binary);
                  g << s;
                  return "edited " + arg(a, "path");
              }});
    add_tool({"list_dir", "List files under a directory of the workspace (recursive, up to 300 entries).",
              {{"path", "string", "Directory, default the workspace root", false}},
              [this](const ToolArgs & a, Agent &) -> std::string {
                  const std::string p = resolve(arg(a, "path", "."));
                  if (p.empty()) return "error: path is outside the workspace";
                  std::vector<std::string> names;
                  std::error_code ec;
                  for (auto it = fs::recursive_directory_iterator(p, fs::directory_options::skip_permission_denied, ec); !ec && it != fs::recursive_directory_iterator(); it.increment(ec)) {
                      const std::string name = it->path().filename().string();
                      if (name == ".git" || name == "__pycache__" || name == "node_modules" || name == ".pytest_cache") { it.disable_recursion_pending(); continue; }
                      if (it->is_regular_file(ec)) names.push_back(fs::relative(it->path(), cfg_.workspace, ec).string());
                      if (names.size() >= 300) break;
                  }
                  std::sort(names.begin(), names.end());
                  std::string out;
                  for (auto & n : names) out += n + "\n";
                  return out.empty() ? "(no files)" : out;
              }});
    add_tool({"run", "Run a shell command in the workspace inside a sandbox without network access. Returns the exit status and output.",
              {{"command", "string", "bash command line"}, {"timeout", "integer", "Seconds, default 120", false}},
              [this](const ToolArgs & a, Agent &) -> std::string {
                  auto r = shell(arg(a, "command"), atoi(arg(a, "timeout", std::to_string(cfg_.run_timeout_s)).c_str()));
                  return "exit status " + std::to_string(r.first) + "\n" + r.second;
              }});
    add_tool({"set_notes", "Replace your working notes. Notes survive context compaction; keep them short and current.",
              {{"text", "string", "The complete new notes"}},
              [](const ToolArgs & a, Agent & ag) -> std::string {
                  ag.notes() = arg(a, "text");
                  return "notes saved";
              }});

    // ---- memory ----
    add_tool({"mem_search", "Search archived memory (all agents, all earlier context). Returns addresses with snippets; read a hit with mem_read before relying on it.",
              {{"query", "string", "Words to look for"},
               {"kind", "string", "Optional filter: user, assistant, tool_call, tool_result, plan, decision, file_change, error, test_result, agent_message, note", false},
               {"k", "integer", "Number of hits, default 8", false}},
              [this](const ToolArgs & a, Agent & ag) -> std::string {
                  int mask = -1;
                  Kind kd;
                  if (!arg(a, "kind").empty()) {
                      if (!kind_from_string(arg(a, "kind"), &kd)) return "error: unknown kind";
                      mask = 1 << (int) kd;
                  }
                  const std::string q = arg(a, "query");
                  const std::vector<Hit> hits = mem_.search(q, std::max(1, atoi(arg(a, "k", "8").c_str())), mask);
                  ag.last_query = q;
                  std::string out;
                  std::set<Addr> seen;
                  for (const Hit & h : hits) {
                      char b[64];
                      snprintf(b, sizeof(b), " score %.1f", h.score);
                      out += "#" + std::to_string(h.addr) + " [" + to_string(h.kind) + ", agent " + std::to_string(h.agent) + "]" + b + "\n  " + h.snippet + "\n";
                      seen.insert(h.addr);
                  }
                  if (ag.config().engramer) {
                      std::string extra;
                      for (const auto & pr : predictor_.predict(q, 4)) {
                          if (seen.count(pr.first)) continue;
                          Segment s;
                          if (!mem_.read(pr.first, &s)) continue;
                          std::string sn = s.text.substr(0, 160);
                          for (char & ch : sn) if (ch == '\n') ch = ' ';
                          extra += "#" + std::to_string(pr.first) + " [" + to_string(s.kind) + "]\n  " + sn + "\n";
                          ag.proposed.insert(pr.first);
                          predictor_.proposals++;
                      }
                      if (!extra.empty()) out += "Addresses read after similar searches before (hints, not matches):\n" + extra;
                  }
                  return out.empty() ? "no hits; try other words" : out;
              }});
    auto show = [this](Addr addr, Agent & ag, bool learn) -> std::string {
        Segment s;
        if (!mem_.read(addr, &s)) return "error: no segment at that address";
        if (learn && !ag.last_query.empty()) predictor_.observe(ag.last_query, addr);
        if (ag.proposed.count(addr)) { predictor_.proposals_used++; ag.proposed.erase(addr); }
        char b[160];
        snprintf(b, sizeof(b), "#%llu [%s, agent %d, t=%.0fs, cause #%llu, prev #%llu, next #%llu]\n", (unsigned long long) s.addr, to_string(s.kind), s.agent,
                 s.time, (unsigned long long) s.cause, (unsigned long long) s.prev, (unsigned long long) s.next);
        return b + s.text;
    };
    add_tool({"mem_read", "Read the archived segment at an address, with its provenance.", {{"addr", "integer", "Address (the number after #)"}},
              [show](const ToolArgs & a, Agent & ag) { return show((Addr) atoll(arg(a, "addr").c_str()), ag, true); }});
    add_tool({"mem_prev", "Read the segment that precedes an address in the same agent's timeline.", {{"addr", "integer", "Address"}},
              [this, show](const ToolArgs & a, Agent & ag) -> std::string {
                  const Addr p = mem_.prev((Addr) atoll(arg(a, "addr").c_str()));
                  return p ? show(p, ag, true) : std::string("no earlier segment");
              }});
    add_tool({"mem_next", "Read the segment that follows an address in the same agent's timeline.", {{"addr", "integer", "Address"}},
              [this, show](const ToolArgs & a, Agent & ag) -> std::string {
                  const Addr n = mem_.next((Addr) atoll(arg(a, "addr").c_str()));
                  return n ? show(n, ag, true) : std::string("no later segment");
              }});
    add_tool({"mem_trace", "Show what led to a segment (its chain of causes) and what it led to.", {{"addr", "integer", "Address"}},
              [this](const ToolArgs & a, Agent &) -> std::string {
                  const Addr addr = (Addr) atoll(arg(a, "addr").c_str());
                  std::string out;
                  auto line = [this](Addr x) {
                      Segment s;
                      if (!mem_.read(x, &s)) return std::string();
                      std::string sn = s.text.substr(0, 140);
                      for (char & ch : sn) if (ch == '\n') ch = ' ';
                      return "  #" + std::to_string(x) + " [" + to_string(s.kind) + ", agent " + std::to_string(s.agent) + "] " + sn + "\n";
                  };
                  out += "caused by (nearest first):\n";
                  for (Addr x : mem_.trace(addr)) out += line(x);
                  out += "led to:\n";
                  for (Addr x : mem_.effects(addr)) out += line(x);
                  return out;
              }});
    add_tool({"mem_pin", "Pin a segment: it is shown in full after every context compaction.", {{"addr", "integer", "Address"}},
              [this](const ToolArgs & a, Agent & ag) -> std::string {
                  Segment s;
                  const Addr addr = (Addr) atoll(arg(a, "addr").c_str());
                  if (!mem_.read(addr, &s)) return "error: no segment at that address";
                  ag.pins().insert(addr);
                  return "pinned #" + std::to_string(addr) + " (" + std::to_string(ag.pins().size()) + " pinned)";
              }});
    add_tool({"mem_release", "Unpin a segment.", {{"addr", "integer", "Address"}},
              [](const ToolArgs & a, Agent & ag) -> std::string {
                  return ag.pins().erase((Addr) atoll(arg(a, "addr").c_str())) ? "released" : "was not pinned";
              }});
    add_tool({"mem_write", "Record something worth finding later (a decision, a plan, a note). Returns its address.",
              {{"kind", "string", "decision, plan or note"}, {"text", "string", "What to record"}},
              [this](const ToolArgs & a, Agent & ag) -> std::string {
                  Kind kd = Kind::Note;
                  kind_from_string(arg(a, "kind", "note"), &kd);
                  const Addr addr = mem_.write(kd, ag.id(), 0, mem_.last_of(ag.id()), arg(a, "text"));
                  return "recorded at #" + std::to_string(addr);
              }});

    // ---- subagents ----
    add_tool({"delegate", "Give a self-contained subtask to a subagent and wait for its report.", {{"task", "string", "Complete instructions for the subtask"}},
              [this](const ToolArgs & a, Agent & ag) -> std::string {
                  AgentConfig c = ag.config();
                  c.can_spawn = false;
                  const AgentId id = spawn(ag.id(), arg(a, "task"), c);
                  const AgentResult r = join(id);
                  return "subagent " + std::to_string(id) + " (" + r.status + ", timeline ends at #" + std::to_string(mem_.last_of(id)) + "):\n" + r.text;
              }});
    add_tool({"spawn_agent", "Start a subagent on a self-contained subtask without waiting. Returns its id; collect the report with join_agent.",
              {{"task", "string", "Complete instructions for the subtask"}},
              [this](const ToolArgs & a, Agent & ag) -> std::string {
                  AgentConfig c = ag.config();
                  c.can_spawn = false;
                  return "started subagent " + std::to_string(spawn(ag.id(), arg(a, "task"), c));
              }});
    add_tool({"join_agent", "Wait for a subagent started with spawn_agent and return its report.", {{"id", "integer", "Subagent id"}},
              [this](const ToolArgs & a, Agent &) -> std::string {
                  const AgentId id = atoi(arg(a, "id").c_str());
                  const AgentResult r = join(id);
                  return "subagent " + std::to_string(id) + " (" + r.status + ", timeline ends at #" + std::to_string(mem_.last_of(id)) + "):\n" + r.text;
              }});
}

}  // namespace housho
