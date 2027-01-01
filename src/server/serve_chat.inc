// /v1/chat/completions for a model family whose chat format is not the old ChatML one (today: Muse Glimmer).
// Included by serve.cpp inside its namespace; the old model's endpoint in serve.cpp is not touched by this file.
//
// What it does beyond the old endpoint:
//   rendering   by the model's chat format (housho/chat_format.h): system turn, tools, reasoning strength, history
//   sampling    temperature / top_p / top_k / seed of the request; without them the model file's values
//   parsing     the generated tokens are split into reasoning, visible text and tool calls as they arrive
//   streaming   "stream": true sends OpenAI-style chunks (delta.reasoning_content, delta.content, delta.tool_calls);
//               a client that goes away cancels the generation
//   sessions    "session_id": the context stays on the GPU after the reply. The next request with that id whose
//               messages continue the previous ones (the same messages, the assistant's reply, then new ones)
//               evaluates only the new turns; anything else starts the context again. An idle session gives its
//               place to a request that needs one (least recently used first) and starts again when it returns.
//   fork        "fork_from": "<session id>" with a new "session_id": the new session starts as a copy of the other
//               one's context (shared KV pages), which is not changed
//   cancel      POST /v1/chat/cancel {"session_id": ...} stops the generation running in that session
//   close       DELETE /v1/chat/sessions/<id> (and DELETE /v1/sessions/<id> for an id that is a chat session)

struct ChatSess {
    std::set<uint64_t> mem_seen;                     // messages already in the episodic log
    std::map<size_t, std::string> mem_injected;      // message index -> the memory text put after it (re-applied every turn)
    std::set<std::string> mem_ids;                   // memories this session already holds
    std::string id;
    bool busy = false;                   // a request is running in it (S.chat_mu)
    CtxId ctx = -1;                      // holds one place while >= 0
    bool valid = false;                  // ctx holds exactly: `prompt`, then the model's reply to it
    std::string prompt;                  // the rendering the last reply was generated from
    size_t n_messages = 0;               // messages of that request
    bool ended = false;                  // the model ended that reply itself
    std::atomic<bool> cancel{false};
    int64_t last_ms = 0;
    long requests = 0;
    long saved_requests = -1;            // `requests` when the context was last written to disk
};

struct ChatState {
    std::mutex mu;
    std::condition_variable cv;
    std::map<std::string, std::shared_ptr<ChatSess>> sessions;
    std::atomic<long> requests{0}, continued{0}, restarted{0}, forks{0}, cancelled{0}, evicted{0}, streamed{0};
    std::atomic<long> reasoning_tokens{0}, visible_tokens{0}, call_tokens{0}, other_tokens{0}, reused_tokens{0};
    std::atomic<long> tool_calls_parsed{0}, tool_calls_malformed{0}, tool_calls_truncated{0};
};
ChatState g_chat;

// ---- sessions on disk (--session-dir): an idle session's context (KV rows, history, rendering) is written to a file and read back
// when the id returns after the server restarted or the session gave its place away. Files: <dir>/<name>.kv and <name>.json.
std::string g_session_dir;
std::atomic<long> g_disk_saved{0}, g_disk_restored{0}, g_disk_failed{0};
std::string chat_file(const std::string & sid) {
    std::string n;
    for (char ch : sid) n += (std::isalnum((unsigned char) ch) || ch == '-' || ch == '_') ? ch : '_';
    if (n.size() > 60) n.resize(60);
    char h[20];
    std::snprintf(h, sizeof(h), "%016zx", std::hash<std::string>{}(sid));
    return g_session_dir + "/" + n + "-" + h;
}
// The caller has marked the session busy (nobody else touches it) and it holds a valid context.
bool chat_persist(Server & S, ChatSess & s) {
    if (g_session_dir.empty() || s.id.empty() || s.ctx < 0 || !s.valid) return false;
    const std::string base = chat_file(s.id);
    try {
        std::vector<Token> hist = S.sched->history(s.ctx);
        if (!S.sched->save_ctx(s.ctx, base + ".kv.tmp")) { g_disk_failed++; return false; }
        json m = {{"sid", s.id}, {"prompt", s.prompt}, {"n_messages", s.n_messages}, {"ended", s.ended}, {"tokens", hist}, {"mem_injected", s.mem_injected}, {"mem_ids", s.mem_ids}, {"mem_seen", s.mem_seen}, {"saved_ms", unix_ms()}};
        { std::ofstream f(base + ".json.tmp"); f << m.dump(); if (!f) { g_disk_failed++; return false; } }
        std::rename((base + ".kv.tmp").c_str(), (base + ".kv").c_str());
        std::rename((base + ".json.tmp").c_str(), (base + ".json").c_str());
        s.saved_requests = s.requests;
        g_disk_saved++;
        return true;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "housho-serve: saving session %s failed: %s\n", s.id.c_str(), e.what());
        g_disk_failed++;
        return false;
    }
}
// ---- KV pressure: idle sessions leave the pool (to disk) before it runs out, not only when the session places do.
// HOUSHO_KV_PRESSURE_LOW_PCT (0 or unset: off): relief starts when a request would leave less than this share of the pool
// free, and then goes on until HOUSHO_KV_PRESSURE_HIGH_PCT (default LOW+10) is free. HOUSHO_KV_PRESSURE_RESERVE: positions
// always kept for the first prompt of a new session (default 16384).
std::atomic<long> g_kv_pressure_evicted{0};
// replies the caller gets nothing from: no token at all / no text and no tool call (e.g. all spent on reasoning)
std::atomic<long> g_replies_no_tokens{0}, g_replies_empty{0};
std::atomic<int64_t> g_kv_reserved{0};           // admitted requests whose prompts have no pages yet
std::mutex g_kv_relief_mu;                       // one relief at a time: a newcomer waits for the eviction in progress

struct ChatKvHold {
    std::atomic<int64_t> n{0};
    void release() { g_kv_reserved -= n.exchange(0); }
    ~ChatKvHold() { release(); }
};

void chat_relieve_kv(Server & S, int64_t need, ChatKvHold * hold) {
    static const double low_pct = std::getenv("HOUSHO_KV_PRESSURE_LOW_PCT") ? atof(std::getenv("HOUSHO_KV_PRESSURE_LOW_PCT")) : 0;
    static const double high_pct = std::getenv("HOUSHO_KV_PRESSURE_HIGH_PCT") ? atof(std::getenv("HOUSHO_KV_PRESSURE_HIGH_PCT")) : low_pct + 10;
    static const int64_t reserve = std::getenv("HOUSHO_KV_PRESSURE_RESERVE") ? atoll(std::getenv("HOUSHO_KV_PRESSURE_RESERVE")) : 16384;
    if (low_pct <= 0) return;
    std::lock_guard<std::mutex> one(g_kv_relief_mu);
    const int64_t low = std::max<int64_t>((int64_t) (S.kv_total * low_pct / 100), reserve);
    const int64_t high = std::max<int64_t>((int64_t) (S.kv_total * high_pct / 100), low);
    auto room = [&] { return S.sched->kv_free_now() - g_kv_reserved.load() - need; };
    if (room() < low) {
        while (room() < high) {
            std::shared_ptr<ChatSess> pick;
            int held = 0;
            {   // the victim: the largest (idle time x positions held)
                std::lock_guard<std::mutex> lk(g_chat.mu);
                const int64_t now = unix_ms();
                double best = -1;
                for (auto & kv : g_chat.sessions) {
                    auto & s = kv.second;
                    if (s->busy || s->ctx < 0) continue;
                    const int n = S.sched->length(s->ctx);
                    const double score = (double) (now - s->last_ms + 1) * n;
                    if (n > 0 && score > best) { best = score; pick = s; held = n; }
                }
                if (!pick) break;
                pick->busy = true;                   // a request for it waits, then reads it back from disk
            }
            if (pick->valid && pick->saved_requests != pick->requests) chat_persist(S, *pick);
            S.sched->release(pick->ctx);
            {
                std::lock_guard<std::mutex> lk(S.mu);
                S.used--;
                S.cv.notify_all();
            }
            {
                std::lock_guard<std::mutex> lk(g_chat.mu);
                pick->ctx = -1;
                pick->valid = false;
                pick->busy = false;
            }
            g_chat.cv.notify_all();
            g_kv_pressure_evicted++;
            std::fprintf(stderr, "housho-serve: KV pressure: session %s (%d tokens) left the pool\n", pick->id.c_str(), held);
        }
    }
    if (hold) { hold->n += need; g_kv_reserved += need; }
}
// The session holds a place and an empty context; fills it from disk. False: no file or it does not fit (the context stays empty).
bool chat_restore(Server & S, ChatSess & s) {
    if (g_session_dir.empty() || s.id.empty() || s.ctx < 0) return false;
    const std::string base = chat_file(s.id);
    std::ifstream f(base + ".json");
    if (!f) return false;
    try {
        json m = json::parse(f);
        if (m.value("sid", "") != s.id) return false;
        std::vector<Token> toks = m["tokens"].get<std::vector<Token>>();
        chat_relieve_kv(S, (int64_t) toks.size(), nullptr);
        if (!S.sched->load_ctx(s.ctx, base + ".kv", toks)) { g_disk_failed++; return false; }
        s.prompt = m["prompt"].get<std::string>();
        s.n_messages = m["n_messages"].get<size_t>();
        s.ended = m.value("ended", false);
        s.mem_injected = m.value("mem_injected", std::map<size_t, std::string>());
        s.mem_ids = m.value("mem_ids", std::set<std::string>());
        s.mem_seen = m.value("mem_seen", std::set<uint64_t>());
        s.valid = true;
        s.saved_requests = s.requests;
        g_disk_restored++;
        return true;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "housho-serve: restoring session %s failed: %s\n", s.id.c_str(), e.what());
        g_disk_failed++;
        return false;
    }
}
// Idle sessions that changed since their last write are written, one at a time, as the session's own request would be waiting.
void chat_persist_idle(Server & S, double idle_s) {
    for (;;) {
        std::shared_ptr<ChatSess> pick;
        {
            std::lock_guard<std::mutex> lk(g_chat.mu);
            const int64_t now = unix_ms();
            for (auto & kv : g_chat.sessions) {
                auto & s = kv.second;
                if (!s->busy && s->ctx >= 0 && s->valid && !s->id.empty() && s->saved_requests != s->requests && now - s->last_ms >= (int64_t) (idle_s * 1000)) { pick = s; break; }
            }
            if (!pick) return;
            pick->busy = true;
        }
        const bool ok = chat_persist(S, *pick);
        if (!ok) pick->saved_requests = pick->requests;          // not again until it changes
        {
            std::lock_guard<std::mutex> lk(g_chat.mu);
            pick->busy = false;
        }
        g_chat.cv.notify_all();
    }
}

// An idle chat session gives up its context. S.mu held. Returns whether one did.
bool chat_evict_idle(Server & S) {
    std::lock_guard<std::mutex> lk(g_chat.mu);
    std::shared_ptr<ChatSess> pick;
    for (auto & kv : g_chat.sessions)
        if (!kv.second->busy && kv.second->ctx >= 0 && (!pick || kv.second->last_ms < pick->last_ms)) pick = kv.second;
    if (!pick) return false;
    if (pick->valid && pick->saved_requests != pick->requests) chat_persist(S, *pick);      // its place goes; the conversation stays on disk
    S.sched->release(pick->ctx);
    pick->ctx = -1;
    pick->valid = false;
    S.used--;
    g_chat.evicted++;
    return true;
}

void chat_take_place(Server & S) {
    std::unique_lock<std::mutex> lk(S.mu);
    while (S.used + 1 > S.capacity) {
        if (chat_evict_idle(S)) continue;
        S.cv.wait_for(lk, std::chrono::milliseconds(200));
    }
    S.used++;
}
void chat_give_place(Server & S) {
    std::lock_guard<std::mutex> lk(S.mu);
    S.used--;
    S.cv.notify_all();
}

// Closes a chat session; false if there is none of that name.
bool chat_close(Server & S, const std::string & id) {
    std::shared_ptr<ChatSess> s;
    {
        std::unique_lock<std::mutex> lk(g_chat.mu);
        auto it = g_chat.sessions.find(id);
        if (it == g_chat.sessions.end()) return false;
        s = it->second;
        s->cancel = true;
        if (s->busy && s->ctx >= 0) S.sched->cancel(s->ctx);
        g_chat.cv.wait_for(lk, std::chrono::seconds(60), [&] { return !s->busy; });
        g_chat.sessions.erase(id);
    }
    if (!g_session_dir.empty() && !id.empty()) {                 // closing a session also removes what was written for it
        std::error_code ec_;
        std::filesystem::remove(chat_file(id) + ".kv", ec_);
        std::filesystem::remove(chat_file(id) + ".json", ec_);
    }
    if (s->ctx >= 0) {
        S.sched->release(s->ctx);
        s->ctx = -1;
        chat_give_place(S);
    }
    return true;
}

bool chat_cancel(Server & S, const std::string & id) {
    std::lock_guard<std::mutex> lk(g_chat.mu);
    auto it = g_chat.sessions.find(id);
    if (it == g_chat.sessions.end() || !it->second->busy) return false;
    it->second->cancel = true;
    if (it->second->ctx >= 0) S.sched->cancel(it->second->ctx);
    return true;
}

json chat_stats() {
    std::lock_guard<std::mutex> lk(g_chat.mu);
    int holding = 0;
    for (auto & kv : g_chat.sessions) holding += kv.second->ctx >= 0;
    return {{"sessions", g_chat.sessions.size()}, {"sessions_holding_a_context", holding}, {"requests", g_chat.requests.load()}, {"streamed", g_chat.streamed.load()},
            {"continued_in_place", g_chat.continued.load()}, {"started_again", g_chat.restarted.load()}, {"forks", g_chat.forks.load()}, {"cancelled", g_chat.cancelled.load()},
            {"idle_sessions_evicted", g_chat.evicted.load()}, {"kv_pressure_evicted", g_kv_pressure_evicted.load()}, {"sessions_saved_to_disk", g_disk_saved.load()}, {"sessions_restored_from_disk", g_disk_restored.load()}, {"sessions_restore_failed", g_disk_failed.load()}, {"replies_no_tokens", g_replies_no_tokens.load()}, {"replies_empty", g_replies_empty.load()}, {"reused_context_tokens", g_chat.reused_tokens.load()},
            {"tool_calls_parsed", g_chat.tool_calls_parsed.load()}, {"tool_calls_malformed", g_chat.tool_calls_malformed.load()},
            {"tool_calls_truncated", g_chat.tool_calls_truncated.load()},
            {"generated", {{"reasoning", g_chat.reasoning_tokens.load()}, {"visible", g_chat.visible_tokens.load()}, {"tool_call", g_chat.call_tokens.load()}, {"framing", g_chat.other_tokens.load()}}}};
}

std::string chat_text_of(const json & content) {
    if (content.is_string()) return content.get<std::string>();
    std::string out;
    if (content.is_array())
        for (const auto & part : content)
            if (part.is_object() && part.value("type", std::string()) == "text") out += part.value("text", std::string());
    return out;
}

// ---- images. An image part (a data: URI) is encoded by a separate vision service (HOUSHO_VISION_URL, tools/vision_serve.py).
// In the text it is the mark "\x02<base>:<n>\x02"; in tokens it is <|image_start|>, n tokens of its own (base .. base+n-1,
// beyond the vocabulary, derived from the image's bytes, so that caches never take one image for another), <|image_end|>.
std::string b64_decode(const std::string & s, size_t from) {
    std::string out;
    uint32_t acc = 0;
    int bits = 0;
    for (size_t i = from; i < s.size(); ++i) {
        const char c = s[i];
        const int v = c >= 'A' && c <= 'Z' ? c - 'A' : c >= 'a' && c <= 'z' ? c - 'a' + 26 : c >= '0' && c <= '9' ? c - '0' + 52 : c == '+' ? 62 : c == '/' ? 63 : -1;
        if (v < 0) continue;
        acc = (acc << 6) | (uint32_t) v, bits += 6;
        if (bits >= 8) bits -= 8, out += (char) (acc >> bits & 0xFF);
    }
    return out;
}

// The mark of one image part, its embeddings registered with the engine. Throws with a message for the caller.
std::string image_mark(Engine & eng, const json & part) {
    const char * url_env = std::getenv("HOUSHO_VISION_URL");
    if (!url_env || !*url_env) throw std::runtime_error("this server reads no images (no vision service is configured)");
    const json u = part.value("image_url", json());
    const std::string uri = u.is_string() ? u.get<std::string>() : u.is_object() ? u.value("url", std::string()) : std::string();
    const size_t comma = uri.find(',');
    if (uri.rfind("data:image/", 0) != 0 || comma == std::string::npos || uri.find(";base64") > comma)
        throw std::runtime_error("an image must be given as a data:image/...;base64, URI (the server fetches nothing)");
    const std::string bytes = b64_decode(uri, comma + 1);
    if (bytes.empty() || bytes.size() > 20u << 20) throw std::runtime_error("image: empty or over 20 MB");
    uint64_t h = 1469598103934665603ULL;
    for (unsigned char c : bytes) h = (h ^ c) * 1099511628211ULL;
    const Token base = (Token) (eng.n_vocab() + (int64_t) (h % 500000) * 4096);

    static std::mutex mu;
    static std::vector<std::pair<Token, std::pair<int, std::vector<float>>>> cache;   // newest last
    std::lock_guard<std::mutex> lk(mu);                                              // one encoding at a time
    std::pair<int, std::vector<float>> got{0, {}};
    for (auto it = cache.begin(); it != cache.end(); ++it)
        if (it->first == base) { got = std::move(it->second); cache.erase(it); break; }
    if (!got.first) {
        httplib::Client cli(url_env);
        cli.set_read_timeout(600, 0);
        const auto r = cli.Post("/encode", bytes, "application/octet-stream");
        if (!r || r->status != 200) throw std::runtime_error("image: the vision service failed" + (r ? ": " + r->body.substr(0, 200) : std::string(" (not reachable)")));
        int32_t n = 0;
        if (r->body.size() > 4) memcpy(&n, r->body.data(), 4);
        const size_t floats = (r->body.size() - 4) / 4;
        if (n <= 0 || n > 4096 || floats % (size_t) n) throw std::runtime_error("image: the vision service answered nonsense");
        got = {n, std::vector<float>(floats)};
        memcpy(got.second.data(), r->body.data() + 4, floats * 4);
    }
    if (!eng.set_external_rows(base, got.second)) throw std::runtime_error("image: the loaded model takes no images");
    const std::string mark = "\x02" + std::to_string(base) + ":" + std::to_string(got.first) + "\x02";
    cache.push_back({base, std::move(got)});
    if (cache.size() > 32) cache.erase(cache.begin());
    return mark;
}

// eng.tokenize for a rendered chat text that may carry image marks.
std::vector<Token> chat_tokens(Engine & eng, const std::string & text) {
    std::vector<Token> out;
    size_t at = 0;
    const auto add = [&](const std::string & t) {
        const std::vector<Token> k = eng.tokenize(t, false, true);
        out.insert(out.end(), k.begin(), k.end());
    };
    for (;;) {
        const size_t a = text.find('\x02', at), b = a == std::string::npos ? a : text.find('\x02', a + 1);
        if (b == std::string::npos) break;
        long base = 0;
        int n = 0;
        if (std::sscanf(text.c_str() + a + 1, "%ld:%d", &base, &n) != 2 || base < eng.n_vocab() || n <= 0 || n > 4096) {
            add(text.substr(at, a + 1 - at));
            at = a + 1;
            continue;
        }
        add(text.substr(at, a - at));
        add("<|image_start|>");
        for (int i = 0; i < n; ++i) out.push_back((Token) (base + i));
        add("<|image_end|>");
        at = b + 1;
    }
    add(text.substr(at));
    return out;
}

// What a streamed reply hands from the scheduler thread to the connection.
struct ChatPipe {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::string> out;
    bool done = false;
    std::atomic<bool> gone{false};       // the client went away
    void push(const std::string & s) {
        { std::lock_guard<std::mutex> lk(mu); out.push_back(s); }
        cv.notify_all();
    }
    void finish() {
        { std::lock_guard<std::mutex> lk(mu); done = true; }
        cv.notify_all();
    }
};

static bool ct_equal(const std::string & a, const std::string & b) {
    if (a.size() != b.size()) return false;
    unsigned char diff = 0;
    for (size_t i = 0; i < a.size(); ++i) diff |= (unsigned char) (a[i] ^ b[i]);
    return diff == 0;
}

static int verify_user_auth(const Server & S, const httplib::Request & req, const std::string & uid, std::string * err) {
    if (S.user_tokens.empty()) return 200; // trusted local loopback isolation mode when no token file configured
    const std::string auth = req.get_header_value("Authorization");
    if (auth.size() <= 7 || auth.compare(0, 7, "Bearer ") != 0) {
        if (err) *err = "missing Authorization: Bearer <token> (HOUSHO_USER_TOKENS_FILE enabled)";
        return 401;
    }
    const std::string tok = auth.substr(7);
    auto it = S.user_tokens.find(uid);
    if (it == S.user_tokens.end()) {
        if (err) *err = "unknown or unauthorized user_id";
        return 403;
    }
    if (!ct_equal(it->second, tok)) {
        if (err) *err = "token does not match user_id";
        return 403;
    }
    return 200;
}

void chat_completion(Server & S, const httplib::Request & req, httplib::Response & res) {
    if (S.sleep) S.sleep->on_user_request_start();
    struct ChatSleepRelease { SleepController * sc; ~ChatSleepRelease() { if (sc) sc->on_user_request_end(); } } sleep_rel{S.sleep};
    Engine & eng = *S.eng;
    Scheduler & sched = *S.sched;
    const ChatFormat & fmt = eng.chat();
    auto bad = [&](int code, const std::string & msg) {
        res.status = code;
        res.set_content(json({{"error", msg}}).dump(), "application/json");
    };
    json o = json::parse(req.body, nullptr, false);
    if (o.is_discarded() || !o.contains("messages") || !o["messages"].is_array()) return bad(400, "body must be JSON with messages");

    // ---- the conversation
    std::vector<ChatMessage> msgs;
    ChatSystem sys;
    std::map<std::string, std::string> schema_of;                // tool name -> parameter schema (typing of the arguments)
    try {
        for (const auto & m : o["messages"]) {
            ChatMessage c;
            c.role = m.value("role", std::string());
            if (m.contains("content")) c.content = chat_text_of(m["content"]);
            c.content.erase(std::remove(c.content.begin(), c.content.end(), '\x02'), c.content.end());    // the mark is ours alone
            if ((c.role == "user" || c.role == "tool") && m.contains("content") && m["content"].is_array())
                for (const auto & part : m["content"]) {
                    const std::string type = part.is_object() ? part.value("type", std::string()) : std::string();
                    if (type == "image_url" || type == "input_image") c.content += image_mark(eng, part);
                }
            if (m.contains("reasoning_content") && m["reasoning_content"].is_string()) c.reasoning = m["reasoning_content"].get<std::string>();
            if (m.contains("name") && m["name"].is_string()) c.name = m["name"].get<std::string>();
            if (m.contains("tool_call_id") && m["tool_call_id"].is_string()) c.tool_call_id = m["tool_call_id"].get<std::string>();
            if (m.contains("tool_calls") && m["tool_calls"].is_array())
                for (const auto & tc : m["tool_calls"]) {
                    const json & f = tc.contains("function") ? tc["function"] : tc;
                    const json args = f.contains("arguments") ? f["arguments"] : json::object();
                    ChatCall k = chat_call_from_json(f.value("name", std::string()), args.is_string() ? args.get<std::string>() : args.dump());
                    if (tc.contains("id") && tc["id"].is_string()) k.id = tc["id"].get<std::string>();
                    c.calls.push_back(std::move(k));
                }
            msgs.push_back(std::move(c));
        }
        if (o.contains("tools") && o["tools"].is_array())
            for (const auto & t : o["tools"]) {
                const json & f = t.contains("function") ? t["function"] : t;
                ChatTool ct;
                ct.name = f.value("name", std::string());
                if (f.contains("description") && f["description"].is_string()) ct.description = f["description"].get<std::string>();
                ct.parameters_json = f.contains("parameters") && f["parameters"].is_object() && !f["parameters"].empty() ? f["parameters"].dump() : "{}";
                schema_of[ct.name] = ct.parameters_json;
                sys.tools.push_back(std::move(ct));
            }
        if (o.contains("reasoning_effort") && o["reasoning_effort"].is_string()) sys.reasoning = o["reasoning_effort"].get<std::string>();
        if (sys.reasoning == "none" || sys.reasoning == "minimal") sys.reasoning = "low";     // the template has no setting below low
        sys.current_date = o.contains("current_date") && o["current_date"].is_string() ? o["current_date"].get<std::string>() : chat_today();
        if (o.contains("response_format") && o["response_format"].is_object() && o["response_format"].value("type", std::string()) == "json_schema")
            sys.response_schema_json = o["response_format"]["json_schema"]["schema"].dump();
        const std::string chat_uid = o.value("user_id", o.value("user", std::string()));
        if (S.brain && S.require_user_id && (chat_uid.empty() || chat_uid == "default")) {
            return bad(400, "user_id is required when HOUSHO_REQUIRE_USER_ID=1");
        }
        if (S.brain && !S.user_tokens.empty()) {
            std::string auth_err;
            const int acode = verify_user_auth(S, req, chat_uid.empty() ? "default" : chat_uid, &auth_err);
            if (acode != 200) return bad(acode, auth_err);
        }
        // Optional opt-in brain index injection for /v1/chat/completions (default OFF = 0 impact on normal chat).
        // Routes per user_id through MultiUserMemory and injects only the fixed stable prefix into the system
        // message so parked KV prefix snapshots remain warm across memory writes.
        if (S.brain && (S.brain_chat_inject || o.value("brain_inject", false))) {
            BrainVault * bv = (S.multi_user && !chat_uid.empty() && chat_uid != "default")
                ? S.multi_user->user(chat_uid).brain.get() : S.brain;
            std::string bidx = bv ? bv->read_stable_prefix(2200) : std::string();
            if (bidx.empty() && bv) bidx = bv->read_index();
            if (!bidx.empty()) {
                if (bidx.size() > 3000) bidx = bidx.substr(0, 3000) + "\n[...]\n";
                const std::string note = "Brain vault index (persistent memory):\n" + bidx;
                bool appended = false;
                for (auto & m : msgs) {
                    if (m.role == "system" || m.role == "developer") {
                        m.content += (m.content.empty() ? "" : "\n\n") + note;
                        appended = true;
                        break;
                    }
                }
                if (!appended) msgs.insert(msgs.begin(), ChatMessage{"system", note, "", {}, "", ""});
            }
        }
    } catch (const std::exception & e) {
        return bad(400, std::string("malformed request: ") + e.what());
    }
    std::string prompt;
    try {
        prompt = fmt.render(msgs, sys, true);
    } catch (const std::exception & e) {
        return bad(400, std::string("the chat template rejects these messages: ") + e.what());
    }

    // "warm": true: put the conversation in memory so that the next request, which adds a user turn, starts from it. The messages
    // must end with an assistant message; the context is made to hold them as if the model had written that last reply, so the next
    // request continues in place (below) and evaluates only its new turn. Nothing is generated.
    const bool warm = o.value("warm", false);                    // evaluate the conversation now, generate nothing
    std::string warm_prev;
    if (warm) {
        if (o.value("session_id", std::string()).empty() || msgs.size() < 2 || msgs.back().role != "assistant") return bad(400, "warm needs a session_id and messages that end with an assistant message");
        try {
            warm_prev = fmt.render(std::vector<ChatMessage>(msgs.begin(), msgs.end() - 1), sys, true);
            const std::string head = fmt.render(msgs, sys, false);
            if (head.size() <= warm_prev.size() || head.compare(0, warm_prev.size(), warm_prev) != 0) return bad(400, "warm: the template does not extend the prompt by the last reply");
            prompt = head;
        } catch (const std::exception & e) {
            return bad(400, std::string("the chat template rejects these messages: ") + e.what());
        }
    }

    // ---- sampling: the request's values, else the model file's
    const Engine::Sampling d = eng.default_sampling();
    GenParams p;
    try {
        p.max_tokens = o.contains("max_completion_tokens") ? o["max_completion_tokens"].get<int>() : o.value("max_tokens", 4096);
        p.temperature = o.value("temperature", d.temperature);
        p.top_p = o.value("top_p", d.top_p);
        p.top_k = o.value("top_k", d.top_k);
        p.seed = o.value("seed", (uint64_t) 0);
    } catch (const std::exception & e) {
        return bad(400, std::string("malformed sampling parameter: ") + e.what());
    }
    if (p.seed == 0) p.seed = (uint64_t) std::chrono::steady_clock::now().time_since_epoch().count() ^ ((uint64_t) S.seq.fetch_add(1) << 40);
    const uint64_t seed_used = p.seed;
    const bool stream = o.value("stream", false);
    const bool want_usage = !stream || (o.contains("stream_options") && o["stream_options"].is_object() && o["stream_options"].value("include_usage", false));
    const std::string sid = o.contains("session_id") && o["session_id"].is_string() ? o["session_id"].get<std::string>() : std::string();
    const std::string fork_from = o.contains("fork_from") && o["fork_from"].is_string() ? o["fork_from"].get<std::string>() : std::string();
    if (!fork_from.empty() && sid.empty()) return bad(400, "fork_from needs a session_id for the new session");

    // ---- the session (a request without session_id gets one of its own for the length of the request)
    std::shared_ptr<ChatSess> sess;
    bool forked = false;
    {
        std::unique_lock<std::mutex> lk(g_chat.mu);
        if (!sid.empty() && g_chat.sessions.count(sid)) {
            sess = g_chat.sessions[sid];
            if (!fork_from.empty()) return bad(409, "session " + sid + " exists already; a fork needs a new session_id");
            g_chat.cv.wait(lk, [&] { return !sess->busy; });
            if (!g_chat.sessions.count(sid) || g_chat.sessions[sid] != sess) return bad(409, "session " + sid + " was closed");
        } else {
            sess = std::make_shared<ChatSess>();
            sess->id = sid;
            if (!fork_from.empty()) {
                auto it = g_chat.sessions.find(fork_from);
                if (it == g_chat.sessions.end()) return bad(404, "no chat session " + fork_from + " to fork from");
                std::shared_ptr<ChatSess> par = it->second;
                g_chat.cv.wait(lk, [&] { return !par->busy; });
                if (par->ctx < 0 || !par->valid) return bad(409, "session " + fork_from + " holds no context to fork (it was cancelled, or gave its place away while idle)");
                lk.unlock();
                chat_take_place(S);
                lk.lock();
                if (par->busy || par->ctx < 0 || !par->valid) {
                    lk.unlock();
                    chat_give_place(S);
                    return bad(409, "session " + fork_from + " changed while the fork waited for a place");
                }
                sess->ctx = sched.create(par->ctx);
                sess->valid = true;
                sess->prompt = par->prompt;
                sess->n_messages = par->n_messages;
                sess->ended = par->ended;
                forked = true;
                g_chat.forks++;
            }
            if (!sid.empty()) g_chat.sessions[sid] = sess;
        }
        sess->busy = true;
        sess->cancel = false;
        sess->last_ms = unix_ms();
        sess->requests++;
    }
    auto leave = [&S, sess, sid](bool keep) {                    // the request is over: the session is free again, or gone
        if (!keep && sess->ctx >= 0) {
            S.sched->release(sess->ctx);
            sess->ctx = -1;
            sess->valid = false;
            chat_give_place(S);
        }
        {
            std::lock_guard<std::mutex> lk(g_chat.mu);
            sess->busy = false;
            sess->last_ms = unix_ms();
        }
        g_chat.cv.notify_all();
    };

    if (sess->ctx < 0 && !sid.empty() && !g_session_dir.empty() && fork_from.empty()) {       // gave its place away, or the server restarted
        std::ifstream have(chat_file(sid) + ".json");
        if (have.good()) {
            have.close();
            chat_take_place(S);
            sess->ctx = sched.create();
            if (chat_restore(S, *sess)) {
                std::fprintf(stderr, "housho-serve: session %s read back from disk (%d tokens)\n", sid.c_str(), sched.length(sess->ctx));
            } else {
                sched.release(sess->ctx);
                sess->ctx = -1;
                sess->valid = false;
                chat_give_place(S);
            }
        }
    }
    if (warm && sess->ctx >= 0 && sess->valid && sess->n_messages + 1 == msgs.size() && sess->prompt == warm_prev) {     // nothing to do
        const int held = sched.length(sess->ctx);
        leave(true);
        res.set_content(json({{"warm", "already"}, {"context_tokens", held}}).dump(), "application/json");
        return;
    }

    // ---- the memory loop: record what happened, recall what bears on it, put it after the newest message
    std::string mem_mode = std::getenv("HOUSHO_MEMORY_LOOP") ? std::getenv("HOUSHO_MEMORY_LOOP") : "";
    int mem_budget = std::getenv("HOUSHO_MEMORY_BUDGET") ? atoi(std::getenv("HOUSHO_MEMORY_BUDGET")) : 512;
    if (!mem_mode.empty() && o.contains("memory") && o["memory"].is_object()) {      // per request: {"source": "none|raw|notes", "budget_tokens": N}
        const std::string src = o["memory"].value("source", std::string());
        if (src == "none") mem_mode = "record";
        else if (src == "raw") mem_mode = "rawlog";
        else if (src == "notes") mem_mode = "notes";
        mem_budget = o["memory"].value("budget_tokens", mem_budget);
    }
    json mem_info = {{"source", mem_mode}, {"searched", false}, {"ids", json::array()}, {"text", ""}};
    const std::string mem_uid = o.value("user_id", o.value("user", std::string()));
    UserMemorySpace * mem = (!warm && !sid.empty() && (mem_mode == "notes" || mem_mode == "rawlog" || mem_mode == "record") && S.multi_user && !mem_uid.empty() && mem_uid != "default")
        ? &S.multi_user->user(mem_uid) : nullptr;
    if (mem && !msgs.empty()) {
        record_chat(*mem->episodic, mem_uid, sid, o.value("model", std::string("housho")), msgs, sess->mem_seen);
        const ChatMessage & last = msgs.back();
        if (mem_mode != "record" && (last.role == "user" || last.role == "tool")) {   // a tool result says what the task is about
            size_t from = last.content.size() > 1500 ? last.content.size() - 1500 : 0;
            while (from < last.content.size() && ((unsigned char) last.content[from] & 0xC0) == 0x80) ++from;      // whole characters
            std::string query = last.content.substr(from);
            for (auto it = msgs.rbegin(); last.role == "tool" && it != msgs.rend(); ++it)
                if (it->role == "user") { size_t to = std::min<size_t>(it->content.size(), 600); while (to && to < it->content.size() && ((unsigned char) it->content[to] & 0xC0) == 0x80) --to; query = it->content.substr(0, to) + "\n" + query; break; }
            const auto t_search = std::chrono::steady_clock::now();
            const auto count = [&](const std::string & t) { return (int) chat_tokens(eng, t).size(); };
            int left = mem_budget;                                      // the budget is the session's total, not one injection's
            for (const auto & kv : sess->mem_injected) left -= count(kv.second);
            const Recall r = recall(*mem->brain, *mem->episodic, mem_uid, sid, mem_mode, query, left, sess->mem_ids, count);
            mem_info = {{"source", mem_mode}, {"searched", true}, {"ids", r.ids}, {"count", r.ids.size()}, {"search_ms", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_search).count()}, {"text", r.text}, {"ranking", r.ranking}};
            std::fprintf(stderr, "housho-serve: recall session=%s mode=%s ids=%zu\n%s", sid.c_str(), mem_mode.c_str(), r.ids.size(), r.ranking.c_str());
            if (!r.text.empty()) {
                std::string recalled = r.text;               // a remembered image mark must not ask for that image
                recalled.erase(std::remove(recalled.begin(), recalled.end(), '\x02'), recalled.end());
                sess->mem_injected[msgs.size() - 1] = recalled;
                sess->mem_ids.insert(r.ids.begin(), r.ids.end());
                record_recall(*mem->episodic, mem_uid, sid, r.ids);
            }
        }
        bool changed = false;
        for (const auto & kv : sess->mem_injected)
            if (kv.first < msgs.size()) msgs[kv.first].content += "\n\n" + kv.second, changed = true;
        if (changed) prompt = fmt.render(msgs, sys, true);
    }

    // ---- what has to be evaluated: only the new turns when the context holds the conversation so far
    std::vector<Token> toks;
    bool continued = false;
    int reused = 0;
    if (sess->ctx >= 0 && sess->valid && msgs.size() > sess->n_messages && msgs[sess->n_messages].role == "assistant" &&
        prompt.compare(0, sess->prompt.size(), sess->prompt) == 0) {
        std::string head;                                        // the conversation up to and including that reply, as the template writes it
        try {
            head = fmt.render(std::vector<ChatMessage>(msgs.begin(), msgs.begin() + sess->n_messages + 1), sys, false);
        } catch (const std::exception &) {
        }
        if (head.size() >= sess->prompt.size() && head.size() <= prompt.size() && prompt.compare(0, head.size(), head) == 0) {
            toks = chat_tokens(eng, fmt.after_turn(sess->ended) + prompt.substr(head.size()));
            reused = sched.length(sess->ctx);
            continued = true;
        }
    }
    if (!continued) {
        toks = chat_tokens(eng, prompt);
        if (sess->ctx >= 0) {                                    // the place stays, the context starts again
            sched.release(sess->ctx);
            sess->ctx = -1;
            if (sess->requests > 1 || forked) g_chat.restarted++;
        } else {
            chat_take_place(S);
        }
        sess->valid = false;
        sess->ctx = sched.create();
        // A context that starts from nothing parks a snapshot after the system turn (instructions and tools), which
        // every conversation with the same system turn shares: the next such request starts from the snapshot and
        // evaluates only what follows (Scheduler::try_reuse). The snapshots take the places --snapshots reserves.
        // The boundary is the system turn as rendered alone; it counts only if the tokens of the whole prompt
        // begin with the tokens of that text.
        if (!msgs.empty() && (msgs[0].role == "system" || msgs[0].role == "developer")) {
            try {
                const std::string head = fmt.render(std::vector<ChatMessage>(msgs.begin(), msgs.begin() + 1), sys, false);
                if (!head.empty() && head.size() < prompt.size() && prompt.compare(0, head.size(), head) == 0) {
                    const std::vector<Token> ht = chat_tokens(eng, head);
                    if (!ht.empty() && ht.size() < toks.size() && std::equal(ht.begin(), ht.end(), toks.begin())) p.cache_prefix = (int) ht.size();
                }
                // "cache_marks": [n, ...]: byte lengths of shorter starts of the system message that other conversations
                // share (company rules, then a unit's). One more snapshot at each, as far as its tokens begin the prompt.
                const size_t at = msgs[0].content.empty() ? std::string::npos : head.find(msgs[0].content);
                if (p.cache_prefix > 0 && at != std::string::npos && o.contains("cache_marks") && o["cache_marks"].is_array()) {
                    for (const auto & m : o["cache_marks"]) {
                        if (p.cache_marks.size() >= 8 || !m.is_number_integer()) break;
                        const int64_t n = m.get<int64_t>();
                        if (n <= 0 || n >= (int64_t) msgs[0].content.size()) continue;
                        const std::vector<Token> mt = chat_tokens(eng, head.substr(0, at + (size_t) n));
                        int same = 0;        // the last token of a cut text may differ from the whole text's
                        while (same < (int) mt.size() && same < p.cache_prefix && mt[(size_t) same] == toks[(size_t) same]) ++same;
                        if (same > 0 && same < p.cache_prefix && (p.cache_marks.empty() || same > p.cache_marks.back())) p.cache_marks.push_back(same);
                    }
                }
            } catch (const std::exception &) {
            }
        }
    }
    if (reused + (int) toks.size() + 16 > eng.n_ctx_seq()) {
        const int n = reused + (int) toks.size();
        leave(continued && !sid.empty());
        return bad(400, "context_length_exceeded: the prompt has " + std::to_string(n) + " tokens, the limit is " + std::to_string(eng.n_ctx_seq()));
    }
    p.max_tokens = std::max(1, std::min(p.max_tokens, eng.n_ctx_seq() - reused - (int) toks.size() - 8));
    if (warm) p.max_tokens = 0;                                  // the scheduler then only evaluates the prompt
    auto kv_hold = std::make_shared<ChatKvHold>();       // released at the first token, or with the request
    chat_relieve_kv(S, (int64_t) toks.size() + std::min(p.max_tokens, 4096), kv_hold.get());
    g_chat.requests++;
    if (continued) { g_chat.continued++; g_chat.reused_tokens += reused; }

    housho_trace({{"kind", "chat_prompt"}, {"session", sid}, {"prompt", prompt}, {"seed", p.seed}});
    const std::string cid = "chatcmpl-" + std::to_string(S.seq.fetch_add(1));
    const std::string model = o.value("model", std::string("housho"));
    const long call_base = S.seq.fetch_add(64);
    std::shared_ptr<ChatPipe> pipe = stream ? std::make_shared<ChatPipe>() : nullptr;
    std::shared_ptr<ChatStreamParser> parser(fmt.stream(false).release());
    auto n_calls = std::make_shared<int>(0);
    auto call_json = [schema_of, call_base](const ChatCall & c, int index) {
        const auto it = schema_of.find(c.name);
        return json({{"index", index}, {"id", "call_" + std::to_string(call_base + index)}, {"type", "function"},
                     {"function", {{"name", c.name}, {"arguments", chat_arguments_json(c, it == schema_of.end() ? std::string("{}") : it->second)}}}});
    };
    auto chunk = [cid, model](const json & delta, const json & finish) {
        return "data: " + json({{"id", cid}, {"object", "chat.completion.chunk"}, {"model", model},
                                {"choices", json::array({{{"index", 0}, {"delta", delta}, {"finish_reason", finish}}})}}).dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
    };
    auto emit = [pipe, chunk, call_json, n_calls](const std::vector<ChatStreamParser::Delta> & ds) {
        if (!pipe) return;
        for (const auto & dl : ds) {
            if (dl.kind == ChatStreamParser::Delta::Reasoning) pipe->push(chunk({{"reasoning_content", dl.text}}, nullptr));
            else if (dl.kind == ChatStreamParser::Delta::Visible) pipe->push(chunk({{"content", dl.text}}, nullptr));
            else pipe->push(chunk({{"tool_calls", json::array({call_json(dl.call, (*n_calls)++)})}}, nullptr));
        }
    };
    p.on_token = [sess, pipe, parser, emit, kv_hold](Token t) {  // scheduler thread
        kv_hold->release();
        if (sess->cancel.load() || (pipe && pipe->gone.load())) return false;
        emit(parser->feed(t));
        return true;
    };

    std::string ep_uid = o.value("user_id", o.value("user", std::string("default")));
    if (ep_uid.empty()) ep_uid = "default";
    std::string last_user_msg;
    for (auto it = msgs.rbegin(); it != msgs.rend(); ++it) {
        if (it->role == "user" && !it->content.empty()) { last_user_msg = it->content.substr(0, 4000); break; }
    }
    // The generation and what follows it; for a streamed reply this runs on a thread of its own.
    auto work = [&S, &eng, &sched, sess, sid, prompt, n_msgs = msgs.size(), toks, p, pipe, parser, emit, chunk, call_json, leave, cid, model, continued, reused, forked,
                 fork_from, mem_info, want_usage, seed_used, n_calls, warm, warm_prev, ep_uid, last_user_msg, kv_hold]() -> std::pair<int, json> {
        if (pipe) pipe->push(chunk({{"role", "assistant"}}, nullptr));
        const GenResult r = sched.generate(sess->ctx, toks, p).get();
        kv_hold->release();
        emit(parser->finish());
        const ParsedTurn turn = parser->turn();
        const bool cancelled = r.reason == StopReason::Callback || r.reason == StopReason::Cancelled;
        if (cancelled) g_chat.cancelled++;
        g_chat.reasoning_tokens += turn.reasoning_tokens;
        if (!warm && !cancelled && r.reason != StopReason::Error) {
            if (r.tokens.empty()) g_replies_no_tokens++;
            if (turn.visible.empty() && turn.calls.empty()) g_replies_empty++;
        }
        g_chat.visible_tokens += turn.visible_tokens;
        g_chat.call_tokens += turn.call_tokens;
        g_chat.other_tokens += turn.other_tokens;
        if (!turn.calls.empty()) g_chat.tool_calls_parsed += (long) turn.calls.size();
        if (!turn.malformed.empty()) g_chat.tool_calls_malformed++;
        if (turn.truncated_call) g_chat.tool_calls_truncated++;
        // the context is reusable when it holds a whole reply (or one the token limit cut)
        const bool reusable = !sid.empty() && (r.reason == StopReason::Eog || r.reason == StopReason::MaxTokens);
        if (reusable) {
            sess->valid = true;
            sess->prompt = warm ? warm_prev : prompt;
            sess->n_messages = warm ? n_msgs - 1 : n_msgs;       // warm: the last message plays the reply the context holds
            sess->ended = warm ? true : r.reason == StopReason::Eog;
        }
        const int n_prompt = reused + r.n_prompt, cached = reused + r.n_prompt_cached;
        const json usage = {{"prompt_tokens", n_prompt}, {"completion_tokens", r.tokens.size()}, {"total_tokens", n_prompt + (int) r.tokens.size()},
                            {"prompt_tokens_details", {{"cached_tokens", cached}}},
                            {"completion_tokens_details", {{"reasoning_tokens", turn.reasoning_tokens}, {"visible_tokens", turn.visible_tokens},
                                                           {"tool_call_tokens", turn.call_tokens}, {"framing_tokens", turn.other_tokens}}}};
        // what the runtime did with the request (not part of the OpenAI schema)
        json info = {{"architecture", eng.architecture()}, {"chat_format", eng.chat().family()}, {"stop_reason", to_string(r.reason)}, {"cancelled", cancelled},
                     {"context", continued ? "continued" : forked ? "fork, started again" : "new"}, {"evaluated_prompt_tokens", r.n_prompt}, {"reused_context_tokens", reused},
                     {"sampling", {{"temperature", p.temperature}, {"top_p", p.top_p}, {"top_k", p.top_k}, {"seed", seed_used}}},
                     {"queue_s", r.t_queue}, {"first_token_s", r.ttft}, {"total_s", r.t_total}, {"raw", json::parse(clean(turn.raw))}};
        if (mem_info.value("source", std::string()) != "") info["memory"] = mem_info;
        if (forked) info["forked_from"] = fork_from;
        if (!sid.empty()) info["session_id"] = sid;
        if (turn.truncated_call) info["truncated_tool_call"] = true;
        if (!turn.malformed.empty()) info["malformed_tool_call"] = turn.malformed;
        const char * finish = cancelled ? "cancelled" : !turn.calls.empty() ? "tool_calls" : r.reason == StopReason::MaxTokens ? "length" : "stop";
        std::pair<int, json> out{200, json()};
        if (r.reason == StopReason::Error) {
            // a full pool passes: the caller may try again
            out = {r.error == "KV cache is full" ? 503 : 500, json({{"error", r.error}})};
            if (pipe) pipe->push("data: " + out.second.dump() + "\n\n");
        } else if (pipe) {
            pipe->push(chunk(json::object(), finish));
            if (want_usage)
                pipe->push("data: " + json({{"id", cid}, {"object", "chat.completion.chunk"}, {"model", model}, {"choices", json::array()}, {"usage", usage}, {"housho", info}})
                                          .dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n");
        } else {
            json msg = {{"role", "assistant"}, {"content", json::parse(clean(turn.visible))}};
            if (!turn.reasoning.empty()) msg["reasoning_content"] = json::parse(clean(turn.reasoning));
            if (!turn.calls.empty()) {
                msg["tool_calls"] = json::array();
                for (size_t i = 0; i < turn.calls.size(); ++i) {
                    json c = call_json(turn.calls[i], (int) i);
                    c.erase("index");
                    msg["tool_calls"].push_back(c);
                }
            }
            out.second = {{"id", cid}, {"object", "chat.completion"}, {"model", model},
                          {"choices", json::array({{{"index", 0}, {"message", msg}, {"finish_reason", finish}}})}, {"usage", usage}, {"housho", info}};
        }
        leave(reusable);
        // Append completed chat turn to per-user L2 EpisodicLog (secret-scrubbed; skips warm/cancelled/error).
        const char * mm = std::getenv("HOUSHO_MEMORY_LOOP");
        if (mm && *mm && !warm && !cancelled && r.reason != StopReason::Error && !sid.empty() && S.multi_user && ep_uid != "default") {
            // the reply of a last turn never comes back with a later request: record it now
            record_chat(*S.multi_user->user(ep_uid).episodic, ep_uid, sid, model, {ChatMessage{"assistant", turn.visible, "", {}, "", ""}}, sess->mem_seen);
        } else if (!warm && !cancelled && r.reason != StopReason::Error && S.episodic) {
            EpisodicLog * ep = (S.multi_user && !ep_uid.empty() && ep_uid != "default")
                ? S.multi_user->user(ep_uid).episodic.get() : S.episodic;
            if (ep) {
                if (!last_user_msg.empty()) {
                    EpisodicEvent ev;
                    ev.session_id = sid.empty() ? cid : sid;
                    ev.user_id = ep_uid;
                    ev.kind = "user";
                    ev.model = model;
                    ev.text = last_user_msg;
                    ep->append(ev);
                }
                if (!turn.visible.empty()) {
                    EpisodicEvent ev;
                    ev.session_id = sid.empty() ? cid : sid;
                    ev.user_id = ep_uid;
                    ev.kind = "assistant";
                    ev.model = model;
                    ev.text = turn.visible.substr(0, 4000);
                    ep->append(ev);
                }
            }
        }
        if (pipe) {
            pipe->push("data: [DONE]\n\n");
            pipe->finish();
        }
        return out;
    };

    if (!stream) {
        const std::pair<int, json> out = work();
        res.status = out.first;
        res.set_content(out.second.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
        return;
    }
    g_chat.streamed++;
    std::thread(work).detach();
    res.set_header("Cache-Control", "no-cache");
    res.set_chunked_content_provider("text/event-stream", [pipe](size_t, httplib::DataSink & sink) {
        std::deque<std::string> take;
        bool done;
        {
            std::unique_lock<std::mutex> lk(pipe->mu);
            pipe->cv.wait_for(lk, std::chrono::milliseconds(250), [&] { return !pipe->out.empty() || pipe->done; });
            take.swap(pipe->out);
            done = pipe->done;
        }
        for (const std::string & s : take)
            if (!sink.write(s.data(), s.size())) { pipe->gone = true; return false; }
        if (!sink.is_writable()) { pipe->gone = true; return false; }
        if (done) sink.done();
        return true;
    }, [pipe](bool ok) { if (!ok) pipe->gone = true; });
}
