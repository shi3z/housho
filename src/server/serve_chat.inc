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
};

struct ChatState {
    std::mutex mu;
    std::condition_variable cv;
    std::map<std::string, std::shared_ptr<ChatSess>> sessions;
    std::atomic<long> requests{0}, continued{0}, restarted{0}, forks{0}, cancelled{0}, evicted{0}, streamed{0};
    std::atomic<long> reasoning_tokens{0}, visible_tokens{0}, call_tokens{0}, other_tokens{0}, reused_tokens{0};
};
ChatState g_chat;

// An idle chat session gives up its context. S.mu held. Returns whether one did.
bool chat_evict_idle(Server & S) {
    std::lock_guard<std::mutex> lk(g_chat.mu);
    std::shared_ptr<ChatSess> pick;
    for (auto & kv : g_chat.sessions)
        if (!kv.second->busy && kv.second->ctx >= 0 && (!pick || kv.second->last_ms < pick->last_ms)) pick = kv.second;
    if (!pick) return false;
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
            {"idle_sessions_evicted", g_chat.evicted.load()}, {"reused_context_tokens", g_chat.reused_tokens.load()},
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

void chat_completion(Server & S, const httplib::Request & req, httplib::Response & res) {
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
    } catch (const std::exception & e) {
        return bad(400, std::string("malformed request: ") + e.what());
    }
    std::string prompt;
    try {
        prompt = fmt.render(msgs, sys, true);
    } catch (const std::exception & e) {
        return bad(400, std::string("the chat template rejects these messages: ") + e.what());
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
            toks = eng.tokenize(fmt.after_turn(sess->ended) + prompt.substr(head.size()), false, true);
            reused = sched.length(sess->ctx);
            continued = true;
        }
    }
    if (!continued) {
        toks = eng.tokenize(prompt, false, true);
        if (sess->ctx >= 0) {                                    // the place stays, the context starts again
            sched.release(sess->ctx);
            sess->ctx = -1;
            if (sess->requests > 1 || forked) g_chat.restarted++;
        } else {
            chat_take_place(S);
        }
        sess->valid = false;
        sess->ctx = sched.create();
        if (const uint64_t sc = share_scope_of(o.contains("share_scope") && o["share_scope"].is_string() ? o["share_scope"].get<std::string>() : std::string(),
                                               req.get_header_value("Authorization"), "chat:" + (sid.empty() ? std::to_string(sess->ctx) : sid)))
            sched.set_scope(sess->ctx, sc);
    }
    if (reused + (int) toks.size() + 16 > eng.n_ctx_seq()) {
        const int n = reused + (int) toks.size();
        leave(continued && !sid.empty());
        return bad(400, "context_length_exceeded: the prompt has " + std::to_string(n) + " tokens, the limit is " + std::to_string(eng.n_ctx_seq()));
    }
    p.max_tokens = std::max(1, std::min(p.max_tokens, eng.n_ctx_seq() - reused - (int) toks.size() - 8));
    g_chat.requests++;
    if (continued) { g_chat.continued++; g_chat.reused_tokens += reused; }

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
    p.on_token = [sess, pipe, parser, emit](Token t) {           // scheduler thread
        if (sess->cancel.load() || (pipe && pipe->gone.load())) return false;
        emit(parser->feed(t));
        return true;
    };

    // The generation and what follows it; for a streamed reply this runs on a thread of its own.
    auto work = [&S, &eng, &sched, sess, sid, prompt, n_msgs = msgs.size(), toks, p, pipe, parser, emit, chunk, call_json, leave, cid, model, continued, reused, forked,
                 fork_from, want_usage, seed_used, n_calls]() -> std::pair<int, json> {
        if (pipe) pipe->push(chunk({{"role", "assistant"}}, nullptr));
        const GenResult r = sched.generate(sess->ctx, toks, p).get();
        emit(parser->finish());
        const ParsedTurn turn = parser->turn();
        const bool cancelled = r.reason == StopReason::Callback || r.reason == StopReason::Cancelled;
        if (cancelled) g_chat.cancelled++;
        g_chat.reasoning_tokens += turn.reasoning_tokens;
        g_chat.visible_tokens += turn.visible_tokens;
        g_chat.call_tokens += turn.call_tokens;
        g_chat.other_tokens += turn.other_tokens;
        // the context is reusable when it holds a whole reply (or one the token limit cut)
        const bool reusable = !sid.empty() && (r.reason == StopReason::Eog || r.reason == StopReason::MaxTokens);
        if (reusable) {
            sess->valid = true;
            sess->prompt = prompt;
            sess->n_messages = n_msgs;
            sess->ended = r.reason == StopReason::Eog;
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
        if (forked) info["forked_from"] = fork_from;
        if (!sid.empty()) info["session_id"] = sid;
        if (turn.truncated_call) info["truncated_tool_call"] = true;
        if (!turn.malformed.empty()) info["malformed_tool_call"] = turn.malformed;
        const char * finish = cancelled ? "cancelled" : !turn.calls.empty() ? "tool_calls" : r.reason == StopReason::MaxTokens ? "length" : "stop";
        std::pair<int, json> out{200, json()};
        if (r.reason == StopReason::Error) {
            out = {500, json({{"error", r.error}})};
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
