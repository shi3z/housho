// housho::Engine without a model: the real tokenizer of the GGUF file and scripted generation (housho/engine_mock.h).
// For CPU tests only; never linked into a program that serves.
#include <nlohmann/json.hpp>

#include <array>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <thread>
#include "housho/engine.h"
#include "housho/chat_format.h"
#include "housho/engine_mock.h"

#include "housho/native/gguf.h"
#include "housho/native/tokenizer.h"

#include <algorithm>
#include <clocale>
#include <cstdio>
#include <mutex>
#include <stdexcept>

namespace housho {

namespace {
std::mutex g_mu;
std::function<mock::Reply(const std::string &)> g_script;
std::vector<std::string> g_records;
}  // namespace

namespace mock {
static TierCounters g_tier;
TierCounters tier_counters() { std::lock_guard<std::mutex> lk(g_mu); return g_tier; }
void reset_tier_counters() { std::lock_guard<std::mutex> lk(g_mu); g_tier = TierCounters(); }
void set_script(std::function<Reply(const std::string &)> fn) {
    std::lock_guard<std::mutex> lk(g_mu);
    g_script = std::move(fn);
}
std::vector<std::string> take_records() {
    std::lock_guard<std::mutex> lk(g_mu);
    std::vector<std::string> r;
    r.swap(g_records);
    return r;
}
}  // namespace mock

struct Engine::Native {
    native::Gguf gguf;
    native::Tokenizer tok;
    std::string arch;
    struct Seq {
        std::vector<Token> hist;         // every token evaluated
        std::vector<Token> reply;        // what the current generation emits
        size_t gen_start = 0;            // hist.size() when the current generation began
        bool last_wanted = false;        // the last token evaluated asked for logits (a generation is running)
        bool away = false;               // memory model: on the host tier
        long used = 0;                   // tick of the last pass that carried it
        std::chrono::steady_clock::time_point left;
        long n_evict = 0, n_restore = 0;
    };
    // memory model (see engine_mock.h)
    int64_t cap = 0;
    bool host = false;
    int restore_ms = 0, soon_ms = 500;
    long tick = 0;
    int64_t used() const { int64_t u = 0; for (const Seq & q : seq) if (!q.away) u += (int64_t) q.hist.size(); return u; }
    void send_away(int s, bool automatic) {
        Seq & q = seq[(size_t) s];
        if (q.away || q.hist.empty()) return;
        q.away = true, q.left = std::chrono::steady_clock::now(), q.n_evict++;
        std::lock_guard<std::mutex> lk(g_mu);
        (automatic ? mock::g_tier.auto_evictions : mock::g_tier.evictions)++;
        mock::g_tier.positions_moved += (long) q.hist.size();
    }
    // room for `need` more positions, pushing out sequences that are not in `keep`, used longest ago first
    bool make_room(int64_t need, const std::vector<char> & keep) {
        while (used() + need > cap) {
            int v = -1;
            for (int s = 0; s < (int) seq.size(); ++s)
                if (!seq[(size_t) s].away && !seq[(size_t) s].hist.empty() && !keep[(size_t) s] && (v < 0 || seq[(size_t) s].used < seq[(size_t) v].used)) v = s;
            if (v < 0 || !host) return false;
            send_away(v, true);
        }
        return true;
    }
    bool bring_back(int s, bool by_pass, const std::vector<char> & keep) {
        Seq & q = seq[(size_t) s];
        if (!q.away) return true;
        if (!make_room((int64_t) q.hist.size(), keep)) return false;
        q.away = false, q.n_restore++;
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - q.left).count();
        std::lock_guard<std::mutex> lk(g_mu);
        mock::g_tier.restores++, mock::g_tier.step_restores += by_pass, mock::g_tier.restores_soon += ms < soon_ms;
        mock::g_tier.positions_moved += (long) q.hist.size();
        return true;
    }
    std::vector<Seq> seq;
    std::vector<Token> next;             // per item of the last decode: the scripted token, -1 without logits
    mutable std::vector<std::vector<float>> logits;
    std::vector<Token> eog;
    explicit Native(const std::string & path) : gguf(path), tok(gguf), arch(gguf.str("general.architecture")) {}
    void record(int s) {
        if (seq[s].hist.empty()) return;
        std::lock_guard<std::mutex> lk(g_mu);
        g_records.push_back(tok.decode(seq[s].hist, true));
    }
};

Engine::Engine(const EngineConfig & cfg) : cfg_(cfg) {
    std::setlocale(LC_NUMERIC, "C");
    native_ = new Native(cfg.model_path);
    Native & n = *native_;
    n.seq.resize(cfg.n_seq_max);
    if (const char * e = getenv("HOUSHO_MOCK_KV_POSITIONS")) n.cap = atoll(e);
    n.host = getenv("HOUSHO_MOCK_KV_HOST") && atoi(getenv("HOUSHO_MOCK_KV_HOST"));
    if (const char * e = getenv("HOUSHO_MOCK_RESTORE_MS")) n.restore_ms = atoi(e);
    if (const char * e = getenv("HOUSHO_MOCK_SOON_MS")) n.soon_ms = atoi(e);
    n_vocab_ = n.tok.n_vocab();
    const bool muse = n.arch == "muse-glimmer";
    for (const char * name : {muse ? "<|eot|>" : "<|im_end|>", muse ? "<|end_of_text|>" : "<|endoftext|>"}) {
        const int32_t id = n.tok.id_of(name);
        if (id >= 0) n.eog.push_back(id);
    }
    if (n.tok.eos() >= 0 && std::find(n.eog.begin(), n.eog.end(), n.tok.eos()) == n.eog.end()) n.eog.push_back(n.tok.eos());
    arch_ = n.arch;
    ChatVocab v;
    v.piece = [this](Token t, bool special) { return native_->tok.piece(t, special); };
    v.id_of = [this](const std::string & text) { return (Token) native_->tok.id_of(text); };
    chat_ = make_chat_format(arch_, std::move(v)).release();
    if (arch_ == "muse-glimmer") {
        sampling_.temperature = (float) n.gguf.f64("general.sampling.temp", 1.0);
        sampling_.top_p = (float) n.gguf.f64("general.sampling.top_p", 0.95);
        sampling_.top_k = (int) n.gguf.u64("general.sampling.top_k", 64);
    }
}

Engine::~Engine() {
    for (int s = 0; s < (int) native_->seq.size(); ++s) native_->record(s);
    delete chat_;
    delete native_;
}

int Engine::n_ctx_seq() const { return cfg_.kv_unified ? cfg_.n_ctx : cfg_.n_ctx / std::max(1, cfg_.n_seq_max); }
bool Engine::is_eog(Token t) const { return std::find(native_->eog.begin(), native_->eog.end(), t) != native_->eog.end(); }
std::vector<Token> Engine::tokenize(const std::string & text, bool add_special, bool parse_special) const {
    const native::Tokenizer & tok = native_->tok;
    std::vector<Token> out = tok.encode(text, parse_special, false);
    if (add_special && tok.add_bos() && tok.bos() >= 0 && (out.empty() || out[0] != tok.bos())) out.insert(out.begin(), tok.bos());
    return out;
}
std::string Engine::piece(Token t, bool special) const { return native_->tok.piece(t, special); }
std::string Engine::detokenize(const std::vector<Token> & toks, bool special) const { return native_->tok.decode(toks, special); }

// Without a script (a server started on this engine, see housho-serve-mock): replies from the file named by
// HOUSHO_MOCK_REPLIES, a JSON array of {"match": text, "text": reply, "end": end token}. The rule whose `match` occurs
// last in the evaluated text answers. HOUSHO_MOCK_STEP_MS: a pause per decode step (a generation that takes time).
static mock::Reply file_reply(const std::string & prompt) {
    static std::vector<std::array<std::string, 3>> rules;
    static std::once_flag once;
    std::call_once(once, [] {
        const char * path = getenv("HOUSHO_MOCK_REPLIES");
        if (!path) return;
        std::ifstream f(path);
        const nlohmann::json j = nlohmann::json::parse(f, nullptr, false);
        if (!j.is_array()) return;
        for (const auto & r : j) rules.push_back({r.value("match", std::string()), r.value("text", std::string()), r.value("end", std::string())});
    });
    mock::Reply out;
    size_t best = std::string::npos;
    for (const auto & r : rules) {
        const size_t at = prompt.rfind(r[0]);
        if (at == std::string::npos || (best != std::string::npos && at < best)) continue;
        best = at;
        out.text = r[1];
        out.end = r[2];
    }
    return out;
}

int Engine::decode(const std::vector<Item> & items) {
    Native & n = *native_;
    static const int step_ms = getenv("HOUSHO_MOCK_STEP_MS") ? atoi(getenv("HOUSHO_MOCK_STEP_MS")) : 0;
    if (step_ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(step_ms));
    if (n.cap > 0) {
        // memory model: the sequences of the pass are on the GPU together with their new positions, or the pass is refused
        std::vector<char> keep(n.seq.size(), 0);
        for (const Item & it : items) if (it.seq >= 0 && it.seq < (int) n.seq.size()) keep[(size_t) it.seq] = 1;
        int64_t in_pass = (int64_t) items.size();
        for (size_t q = 0; q < n.seq.size(); ++q) if (keep[q]) in_pass += (int64_t) n.seq[q].hist.size();
        if (in_pass > n.cap) { std::lock_guard<std::mutex> lk(g_mu); mock::g_tier.kv_full++; return 1; }
        int back = 0;
        for (size_t q = 0; q < n.seq.size(); ++q) {
            if (!keep[q] || !n.seq[q].away) continue;
            if (!n.bring_back((int) q, true, keep)) { std::lock_guard<std::mutex> lk(g_mu); mock::g_tier.kv_full++; return 1; }
            back++;
        }
        if (!n.make_room((int64_t) items.size(), keep)) { std::lock_guard<std::mutex> lk(g_mu); mock::g_tier.kv_full++; return 1; }
        if (back && n.restore_ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(back * n.restore_ms));
        ++n.tick;
        for (size_t q = 0; q < n.seq.size(); ++q) if (keep[q]) n.seq[q].used = n.tick;
    }
    n.next.assign(items.size(), -1);
    n.logits.assign(items.size(), {});
    for (size_t i = 0; i < items.size(); ++i) {
        const Item & it = items[i];
        if (it.seq < 0 || it.seq >= (int) n.seq.size()) return -2;
        Native::Seq & q = n.seq[it.seq];
        if (it.pos != (int) q.hist.size()) {
            std::fprintf(stderr, "mock decode: sequence %d at position %d, expected %zu\n", it.seq, it.pos, q.hist.size());
            return -3;
        }
        if (it.pos >= n_ctx_seq()) return 1;
        const bool continues = q.last_wanted;    // this token is the one the sequence generated last
        q.hist.push_back(it.token);
        q.last_wanted = it.want_logits;
        if (!it.want_logits) continue;
        if (!continues || q.hist.size() < q.gen_start) {
            // a prompt ends here: ask the script what follows
            q.gen_start = q.hist.size();
            q.reply.clear();
            std::function<mock::Reply(const std::string &)> fn;
            {
                std::lock_guard<std::mutex> lk(g_mu);
                fn = g_script;
            }
            mock::Reply r;
            if (fn) r = fn(n.tok.decode(q.hist, true));
            else r = file_reply(n.tok.decode(q.hist, true));
            q.reply = n.tok.encode(r.text, true);
            if (!r.end.empty()) {
                const int32_t e = n.tok.id_of(r.end);
                if (e < 0) throw std::runtime_error("mock engine: no token " + r.end);
                q.reply.push_back(e);
            }
        }
        const size_t at = q.hist.size() - q.gen_start;
        n.next[i] = at < q.reply.size() ? q.reply[at] : n.eog[0];
    }
    return 0;
}

Token Engine::argmax(int i) const { return i >= 0 && i < (int) native_->next.size() ? native_->next[i] : -1; }

const float * Engine::logits(int i) const {
    Native & n = *native_;
    if (i < 0 || i >= (int) n.next.size() || n.next[i] < 0) return nullptr;
    if (n.logits[i].empty()) {
        n.logits[i].assign(n_vocab_, -30.0f);
        n.logits[i][n.next[i]] = 30.0f;   // sampling at any temperature picks the scripted token
    }
    return n.logits[i].data();
}

bool Engine::candidates(int, int, std::vector<Token> *, std::vector<float> *) const { return false; }

void Engine::seq_copy(int src, int dst) {
    Native & n = *native_;
    n.record(dst);
    n.seq[dst] = n.seq[src];
}

void Engine::seq_save(int seq, const std::string & path) const {
    std::ofstream f(path, std::ios::binary);
    const std::vector<Token> & h = native_->seq[(size_t) seq].hist;
    f.write((const char *) h.data(), (std::streamsize) (h.size() * sizeof(Token)));
    if (!f) throw std::runtime_error("mock: cannot write " + path);
}
int  Engine::seq_load(int seq, const std::string & path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return -1;
    std::vector<Token> h((size_t) f.tellg() / sizeof(Token));
    if (native_->cap > 0 && native_->used() + (int64_t) h.size() > native_->cap) throw std::runtime_error("kv pool: out of pages");
    f.seekg(0);
    f.read((char *) h.data(), (std::streamsize) (h.size() * sizeof(Token)));
    native_->seq[(size_t) seq].hist = std::move(h);
    return (int) native_->seq[(size_t) seq].hist.size();
}
void Engine::seq_remove(int seq) {
    native_->record(seq);
    native_->seq[seq] = Native::Seq();
}
int Engine::seq_pos_max(int seq) const { return (int) native_->seq[seq].hist.size() - 1; }
size_t Engine::seq_state_bytes(int) const { return 0; }
int64_t Engine::kv_free_positions() const { return native_->cap > 0 ? native_->cap - native_->used() : (int64_t) 1 << 40; }
bool Engine::kv_fits(const std::vector<int> & seqs, const std::vector<int> & need) const {
    const Native & n = *native_;
    if (n.cap <= 0) return true;
    // with a host tier: what the pass needs together (the others can leave); without: beside everything that is held
    int64_t sum = 0;
    for (int x : need) sum += x;
    if (!n.host) {
        for (int q : seqs) if (n.seq[(size_t) q].away) sum += (int64_t) n.seq[(size_t) q].hist.size();
        return n.used() + sum <= n.cap;
    }
    for (int q : seqs) sum += (int64_t) n.seq[(size_t) q].hist.size();
    return sum <= n.cap;
}
bool Engine::kv_tiered() const { return native_->cap > 0 && native_->host; }
void Engine::prefetch(int seq) {
    Native & n = *native_;
    if (n.cap <= 0 || !n.seq[(size_t) seq].away) return;
    std::vector<char> keep(n.seq.size(), 0);
    keep[(size_t) seq] = 1;
    n.bring_back(seq, false, keep);
}
bool Engine::prefetch_if_free(int seq) {
    Native & n = *native_;
    if (n.cap <= 0 || !n.seq[(size_t) seq].away) return true;
    if (n.used() + (int64_t) n.seq[(size_t) seq].hist.size() > n.cap) return false;
    std::vector<char> keep(n.seq.size(), 1);
    return n.bring_back(seq, false, keep);
}
void Engine::evict(int seq) { if (native_->cap > 0 && native_->host) native_->send_away(seq, false); }
int Engine::state_seats() const { return 0; }
int Engine::state_free() const { return cfg_.n_seq_max; }
void Engine::evict_state(int) {}
void Engine::privatize(int) {}
std::string Engine::transfer_report() const { return "{}"; }
std::string Engine::io_report() const { return "{}"; }
Engine::SeqTier Engine::seq_tier(int seq) const {
    SeqTier t;
    t.kv_evictions = native_->seq[(size_t) seq].n_evict, t.kv_restores = native_->seq[(size_t) seq].n_restore;
    return t;
}
void Engine::tier_unit_bytes(size_t * kv_page, size_t * state) const { *kv_page = 0; *state = 0; }
std::string Engine::memory_report() const { return "{}"; }
std::map<std::string, size_t> Engine::memory_breakdown() const { return {}; }

}  // namespace housho

namespace housho {
bool Engine::set_external_rows(Token, std::vector<float>) { return false; }
}
