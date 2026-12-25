#include "housho/engine.h"
#include "housho/chat_format.h"

#include "llama.h"
#include "llama-ext.h"
#include "ggml-backend.h"

#include <clocale>
#include <stdexcept>

namespace housho {

struct Engine::Batch {
    llama_batch b;
    int cap;
};

static void log_filter(ggml_log_level level, const char * text, void *) {
    if (level == GGML_LOG_LEVEL_ERROR || level == GGML_LOG_LEVEL_WARN) {
        fputs(text, stderr);
    }
}

Engine::Engine(const EngineConfig & cfg) : cfg_(cfg) {
    std::setlocale(LC_NUMERIC, "C");
    if (cfg.quiet) {
        llama_log_set(log_filter, nullptr);
    }
    llama_backend_init();

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = cfg.n_gpu_layers;
    model_ = llama_model_load_from_file(cfg.model_path.c_str(), mp);
    if (!model_) {
        throw std::runtime_error("housho: cannot load model " + cfg.model_path);
    }
    vocab_ = llama_model_get_vocab(model_);
    n_vocab_ = llama_vocab_n_tokens(vocab_);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = cfg.n_ctx;
    cp.n_batch         = cfg.n_batch;
    cp.n_ubatch        = cfg.n_ubatch;
    cp.n_seq_max       = cfg.n_seq_max;
    cp.kv_unified      = cfg.kv_unified;
    cp.n_threads       = cfg.n_threads;
    cp.n_threads_batch = cfg.n_threads;
    cp.no_perf         = true;
    ctx_ = llama_init_from_model(model_, cp);
    if (!ctx_) {
        llama_model_free(model_);
        throw std::runtime_error("housho: cannot create context");
    }

    batch_ = new Batch{llama_batch_init(cfg.n_batch, 0, 1), cfg.n_batch};

    // model family: chat format by general.architecture (this backend only loads the old model: ChatML), sampling
    // defaults as the runtime always had them
    char arch[128] = "";
    if (llama_model_meta_val_str(model_, "general.architecture", arch, sizeof(arch)) > 0) arch_ = arch;
    ChatVocab v;
    v.piece = [this](Token t, bool special) { return piece(t, special); };
    v.id_of = [this](const std::string & text) {
        const std::vector<Token> t = tokenize(text, false, true);
        return t.size() == 1 ? t[0] : (Token) -1;
    };
    chat_ = make_chat_format(arch_, std::move(v)).release();
}

Engine::~Engine() {
    delete chat_;
    if (batch_) {
        llama_batch_free(batch_->b);
        delete batch_;
    }
    if (ctx_) llama_free(ctx_);
    if (model_) llama_model_free(model_);
}

int Engine::n_ctx_seq() const { return (int) llama_n_ctx_seq(ctx_); }

bool Engine::is_eog(Token t) const { return llama_vocab_is_eog(vocab_, t); }

std::vector<Token> Engine::tokenize(const std::string & text, bool add_special, bool parse_special) const {
    std::vector<Token> out(text.size() + 8);
    int n = llama_tokenize(vocab_, text.data(), (int32_t) text.size(), out.data(), (int32_t) out.size(), add_special, parse_special);
    if (n < 0) {
        out.resize(-n);
        n = llama_tokenize(vocab_, text.data(), (int32_t) text.size(), out.data(), (int32_t) out.size(), add_special, parse_special);
    }
    out.resize(n < 0 ? 0 : n);
    return out;
}

std::string Engine::piece(Token t, bool special) const {
    char buf[256];
    int n = llama_token_to_piece(vocab_, t, buf, sizeof(buf), 0, special);
    return n > 0 ? std::string(buf, n) : std::string();
}

std::string Engine::detokenize(const std::vector<Token> & toks, bool special) const {
    std::string s;
    for (Token t : toks) s += piece(t, special);
    return s;
}

int Engine::decode(const std::vector<Item> & items) {
    if ((int) items.size() > batch_->cap) {
        return -100;
    }
    llama_batch & b = batch_->b;
    b.n_tokens = (int32_t) items.size();
    for (size_t i = 0; i < items.size(); ++i) {
        b.token[i]     = items[i].token;
        b.pos[i]       = items[i].pos;
        b.n_seq_id[i]  = 1;
        b.seq_id[i][0] = items[i].seq;
        b.logits[i]    = items[i].want_logits;
    }
    return llama_decode(ctx_, b);
}

const float * Engine::logits(int i) const { return llama_get_logits_ith(ctx_, i); }

Token Engine::argmax(int) const { return -1; }
int64_t Engine::kv_free_positions() const { return (int64_t) 1 << 40; }
void Engine::prefetch(int) {}
bool Engine::prefetch_if_free(int) { return true; }
void Engine::evict(int) {}
int Engine::state_seats() const { return 0; }
int Engine::state_free() const { return 0; }
void Engine::evict_state(int) {}
void Engine::privatize(int) {}
std::string Engine::transfer_report() const { return "{}"; }
std::string Engine::io_report() const { return "{}"; }
bool Engine::kv_tiered() const { return false; }
Engine::SeqTier Engine::seq_tier(int) const { return {}; }
void Engine::tier_unit_bytes(size_t * a, size_t * b) const { *a = 0; *b = 0; }
bool Engine::kv_fits(const std::vector<int> &, const std::vector<int> &) const { return true; }
std::string Engine::memory_report() const { return "{}"; }
bool Engine::candidates(int, int, std::vector<Token> *, std::vector<float> *) const { return false; }

void Engine::seq_copy(int src, int dst) { llama_memory_seq_cp(llama_get_memory(ctx_), src, dst, -1, -1); }

void Engine::seq_remove(int seq) { llama_memory_seq_rm(llama_get_memory(ctx_), seq, -1, -1); }

int Engine::seq_pos_max(int seq) const { return llama_memory_seq_pos_max(llama_get_memory(ctx_), seq); }

size_t Engine::seq_state_bytes(int seq) const { return llama_state_seq_get_size(ctx_, seq); }

std::map<std::string, size_t> Engine::memory_breakdown() const {
    std::map<std::string, size_t> out;
    for (const auto & kv : llama_get_memory_breakdown(ctx_)) {
        const std::string name = ggml_backend_buft_name(kv.first);
        out[name + ".model"]   += kv.second.model;
        out[name + ".context"] += kv.second.context;
        out[name + ".compute"] += kv.second.compute;
    }
    return out;
}

}  // namespace housho
