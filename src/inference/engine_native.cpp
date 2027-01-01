// housho::Engine on the native CUDA engine (src/native). No llama.cpp or GGML code is
// linked into the library built from this file.
//
// Sequences are the engine's slots. A decode call is one native step: single tokens of
// decoding sequences and runs of prompt tokens of others, evaluated together. Greedy
// choices come from the GPU; logits are read back only for the items that ask for them
// through logits().
#include "housho/engine.h"
#include "housho/chat_format.h"

#include <unistd.h>
#include <cstring>
#include <cstdlib>

#include "housho/native/cuda/gpu_model.h"
#include "housho/native/tokenizer.h"

#include "housho/native/cuda/stream.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <clocale>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace housho {

using native::cuda::EngineOptions;
using native::cuda::GpuModel;
using native::cuda::GpuModelTraits;

struct Engine::Native {
    native::Gguf gguf;
    GpuModelTraits traits;               // by general.architecture; throws for an architecture without a native model
    native::Tokenizer tok;
    std::unique_ptr<GpuModel> gpu;
    int max_tokens = 0, page_len = 64;
    int seats = 0;                       // HOUSHO_STATE_SEATS: recurrent states on the GPU at once (0: one per sequence)
    bool kv_check = false;               // HOUSHO_KV_CHECK=1: verify the page bookkeeping after every operation that changes it
    std::vector<int> out_row;            // item -> output row of the last decode, -1: none
    std::vector<int32_t> argmax;         // per output row
    mutable std::vector<std::vector<float>> logits; // per output row, read on demand
    // whole-vocabulary readbacks by logits() (counters only; atomic: the scheduler's sampling threads call logits())
    mutable std::atomic<uint64_t> logits_readbacks{0}, logits_readback_bytes{0}, logits_readback_ns{0};
    std::vector<Token> eog;
    explicit Native(const std::string & path) : gguf(path), traits(runnable(gguf)), tok(gguf) {}
    static GpuModelTraits runnable(const native::Gguf & g) {
        GpuModelTraits t = native::cuda::gpu_model_traits(g);
        if (!t.implemented) throw std::runtime_error("housho: architecture '" + t.architecture + "': the native GPU model is not implemented yet");
        return t;
    }
};

static int env_int(const char * name, int fallback) {
    const char * v = getenv(name);
    return v ? atoi(v) : fallback;
}

Engine::Engine(const EngineConfig & cfg) : cfg_(cfg) {
    std::setlocale(LC_NUMERIC, "C");
    native_ = new Native(cfg.model_path);
    Native & n = *native_;
    EngineOptions o;
    o.n_slots = cfg.n_seq_max;
    // tokens of one step: decoding sequences plus prompt runs
    n.max_tokens = std::min(cfg.n_batch, env_int("HOUSHO_NATIVE_BATCH", 256));
    n.max_tokens = std::max(n.max_tokens, std::min(cfg.n_seq_max, 256));
    o.max_tokens = n.max_tokens;
    o.max_outputs = std::min(cfg.n_seq_max, n.max_tokens);
    o.n_state_bufs = std::max(std::min(env_int("HOUSHO_STATE_BUFS", cfg.n_seq_max), cfg.n_seq_max), std::min(cfg.n_seq_max, n.max_tokens));
    n.seats = std::max(0, std::min(env_int("HOUSHO_STATE_SEATS", 0), cfg.n_seq_max));
    if (n.seats > 0 && !n.traits.has_state) {
        std::fprintf(stderr, "housho: HOUSHO_STATE_SEATS ignored: architecture %s has no recurrent state\n", n.traits.architecture.c_str());
        n.seats = 0;
    }
    if (n.seats > 0) {
        // logical sequences and physical state buffers are separate: the scheduler keeps a step within the seats
        o.n_state_bufs = n.seats;
        o.state_evict_alone = true;
        o.max_outputs = std::min(o.max_outputs, n.seats);
    }
    // kv_unified: n_ctx positions shared by all sequences; otherwise split evenly
    const int per_seq = cfg.kv_unified ? cfg.n_ctx : cfg.n_ctx / std::max(1, cfg.n_seq_max);
    o.max_positions = per_seq;
    // Positional rows come from one pool of pages shared by all sequences (27 KiB per
    // position for qwen4exp; traits.kv_bytes_per_position). It is sized by a VRAM budget, HOUSHO_NATIVE_KV_GIB (default 8), not by
    // n_seq_max times the longest context: decode() reports "no room" (1) when it is full.
    // One spare page per sequence: a fork that continues inside a shared page copies it.
    const double page_mib = (double) n.traits.kv_bytes_per_position / 1024.0 * n.page_len / 1024.0;
    const char * gib = getenv("HOUSHO_NATIVE_KV_GIB");
    const long budget_pages = (long) ((gib ? atof(gib) : 8.0) * 1024.0 / page_mib);
    o.kv_pages = (int) std::min<long>(((long) cfg.n_ctx + n.page_len - 1) / n.page_len + cfg.n_seq_max, budget_pages);
    // host tier for positional pages: HOUSHO_KV_HOST_GIB of pinned host memory (0: off, the default)
    o.kv_host_pages = (int) ((double) env_int("HOUSHO_KV_HOST_GIB", 0) * 1073741824.0 / ((double) n.page_len * (double) n.traits.kv_bytes_per_position));
    // disk tier under the host tier: HOUSHO_KV_DISK_GIB of a file at HOUSHO_KV_DISK_PATH (0: off, the default)
    o.kv_disk_pages = (int) ((double) env_int("HOUSHO_KV_DISK_GIB", 0) * 1073741824.0 / ((double) n.page_len * (double) n.traits.kv_bytes_per_position));
    if (o.kv_disk_pages > 0) {
        const char * dp = getenv("HOUSHO_KV_DISK_PATH");
        o.kv_disk_path = dp && *dp ? dp : std::string(getenv("HOME") ? getenv("HOME") : "/var/tmp") + "/.cache/housho-kv-" + std::to_string((long) getpid()) + ".pages";
    }
    n.gpu = native::cuda::make_gpu_model(n.gguf, o);
    n.kv_check = env_int("HOUSHO_KV_CHECK", 0) != 0;
    cfg_.n_batch = n.max_tokens;
    n_vocab_ = n.gpu->n_vocab();
    for (const std::string & name : n.traits.eog_tokens) {
        const int32_t id = n.tok.id_of(name);
        if (id >= 0) n.eog.push_back(id);
    }
    for (int32_t id : n.traits.eog_ids)
        if (std::find(n.eog.begin(), n.eog.end(), id) == n.eog.end()) n.eog.push_back(id);
    if (n.tok.eos() >= 0 && std::find(n.eog.begin(), n.eog.end(), n.tok.eos()) == n.eog.end()) n.eog.push_back(n.tok.eos());
    arch_ = n.traits.architecture;
    ChatVocab v;
    v.piece = [this](Token t, bool special) { return piece(t, special); };           // knows image tokens
    v.id_of = [this](const std::string & text) { return (Token) native_->tok.id_of(text); };
    chat_ = make_chat_format(arch_, std::move(v)).release();
    // Muse: the sampling its file recommends. The old model keeps the runtime's defaults whatever its file says
    // (it has general.sampling.* keys too; they were never used).
    if (arch_ == "muse-glimmer") {
        sampling_.temperature = (float) n.gguf.f64("general.sampling.temp", 1.0);
        sampling_.top_p = (float) n.gguf.f64("general.sampling.top_p", 0.95);
        sampling_.top_k = (int) n.gguf.u64("general.sampling.top_k", 64);
    }
}

Engine::~Engine() {
    delete chat_;
    delete native_;
}

int Engine::n_ctx_seq() const { return cfg_.kv_unified ? cfg_.n_ctx : cfg_.n_ctx / std::max(1, cfg_.n_seq_max); }

bool Engine::is_eog(Token t) const { return std::find(native_->eog.begin(), native_->eog.end(), t) != native_->eog.end(); }

std::vector<Token> Engine::tokenize(const std::string & text, bool add_special, bool parse_special) const {
    // add_special: the beginning of a sequence. Only a vocabulary that asks for a begin-of-text token (add_bos) is
    // affected; the old model's has none. A text that already starts with the token (the chat format writes it into
    // the system turn) does not get a second one.
    const native::Tokenizer & tok = native_->tok;
    std::vector<Token> out = tok.encode(text, parse_special, false);
    if (add_special && tok.add_bos() && tok.bos() >= 0 && (out.empty() || out[0] != tok.bos())) out.insert(out.begin(), tok.bos());
    return out;
}

bool Engine::set_external_rows(Token base, std::vector<float> rows) { return native_->gpu->set_external_rows(base, std::move(rows)); }

std::string Engine::piece(Token t, bool special) const { return t >= n_vocab_ ? (special ? "<|patch|>" : "") : native_->tok.piece(t, special); }

std::string Engine::detokenize(const std::vector<Token> & toks, bool special) const {
    std::string out;
    for (Token t : toks) out += piece(t, special);
    return out;
}

int Engine::decode(const std::vector<Item> & items) {
    Native & n = *native_;
    GpuModel & gpu = *n.gpu;
    if ((int) items.size() > n.max_tokens) return -100;
    if (items.empty()) return 0;
    // The native engine keeps positions itself and wants the tokens of a sequence next to
    // each other. The scheduler may hand a sequence's prompt out in several parts of one
    // batch (equal shares, then the remainder), so items are grouped by sequence here, in
    // order of first appearance; within a sequence positions must continue where it stands.
    const size_t N = items.size();
    std::vector<int> group_of_seq(cfg_.n_seq_max, -1), next_pos(cfg_.n_seq_max, 0);
    std::vector<std::vector<int>> groups;
    for (size_t i = 0; i < N; ++i) {
        const Item & it = items[i];
        if (it.seq < 0 || it.seq >= cfg_.n_seq_max) return -2;
        int & gi = group_of_seq[it.seq];
        if (gi < 0) {
            gi = (int) groups.size();
            groups.emplace_back();
            next_pos[it.seq] = gpu.position(it.seq);
        }
        if (it.pos != next_pos[it.seq]) {
            std::fprintf(stderr, "native decode: item %zu of %zu, sequence %d at position %d, expected %d (engine position %d)\n", i, N, it.seq, it.pos,
                         next_pos[it.seq], gpu.position(it.seq));
            return -3;
        }
        if (it.pos >= n_ctx_seq()) return 1;
        ++next_pos[it.seq];
        groups[gi].push_back((int) i);
    }
    if (n.seats > 0 && (int) groups.size() > n.seats) {
        std::fprintf(stderr, "native decode: %zu sequences in one step, %d state seats\n", groups.size(), n.seats);
        return -101;
    }
    std::vector<int32_t> tokens(N);
    std::vector<int> slots(N);
    std::vector<char> want(N);
    n.out_row.assign(N, -1);
    int n_out = 0;
    size_t k = 0;
    for (const auto & grp : groups)
        for (int i : grp) {
            const Item & it = items[i];
            tokens[k] = it.token, slots[k] = it.seq, want[k] = it.want_logits;
            if (it.want_logits) n.out_row[i] = n_out++;
            ++k;
        }
    // room: every new position may need a page slot; each run may copy one shared page
    const long new_positions = (long) N, runs = (long) groups.size();
    {
        std::vector<int> batch_slots, batch_new;
        for (const auto & grp : groups) batch_slots.push_back(items[grp[0]].seq), batch_new.push_back((int) grp.size());
        (void) new_positions; (void) runs;
        if (!gpu.kv_step_fits(batch_slots, batch_new)) return 1;         // exact: decode() cannot run out of pages after this
    }
    n.logits.assign(n_out, {});
    try {
        gpu.decode(tokens, slots, want, &n.argmax, nullptr);
        if (n.kv_check) gpu.kv_check();
    } catch (const std::exception & e) {
        std::fprintf(stderr, "housho: decode failed: %s\n", e.what());      // the reason must not be lost with the return code
        return -1;
    }
    return 0;
}

Token Engine::argmax(int i) const {
    const Native & n = *native_;
    if (i < 0 || i >= (int) n.out_row.size() || n.out_row[i] < 0) return -1;
    return n.argmax[n.out_row[i]];
}

// Host tier: start bringing a sequence's positional pages and recurrent state back to the GPU (asynchronous).
void Engine::prefetch(int seq) {
    Native & n = *native_;
    if (!n.gpu->kv_tiered()) return;
    try {
        n.gpu->prefetch(seq);            // all or nothing: without room for every page it changes nothing
        if (n.kv_check) n.gpu->kv_check();
    } catch (const std::exception & e) {
        std::fprintf(stderr, "housho: prefetch failed: %s\n", e.what());   // not expected any more; never silent
        if (n.kv_check) throw;
    }
}
int Engine::state_seats() const { return native_->seats; }
int Engine::state_free() const { return native_->gpu->state_buffers_free(); }
void Engine::evict_state(int seq) { native_->gpu->evict_state(seq); }

bool Engine::prefetch_if_free(int seq) {
    Native & n = *native_;
    if (!n.gpu->kv_tiered() && n.seats == 0) return true;
    const bool ok = n.gpu->prefetch_if_free(seq);
    if (n.kv_check) n.gpu->kv_check();
    return ok;
}

void Engine::privatize(int seq) {
    Native & n = *native_;
    n.gpu->kv_privatize(seq);
    if (n.kv_check) n.gpu->kv_check();
}

void Engine::evict(int seq) {
    Native & n = *native_;
    if (!n.gpu->kv_tiered()) return;
    n.gpu->evict(seq);
    if (n.kv_check) n.gpu->kv_check();
}

// Transfer timing and the disk tier, JSON (see KvTierStats). Call after the work to be measured: completed timings only.
std::string Engine::transfer_report() const {
    const Native & n = *native_;
    const auto & t = n.gpu->kv_tier();       // timings are collected by the engine at the start of each step
    const auto & s = n.gpu->state_stats();
    char b[1280];
    snprintf(b, sizeof b, "{\"xfer_s\":%.4f,\"xfer_batches\":%ld,\"compute_stall_s\":%.4f,\"compute_stalls\":%ld,\"host_wait_s\":%.4f,\"host_waits\":%ld,"
             "\"bytes_to_host\":%zu,\"bytes_to_gpu\":%zu,\"state_bytes_to_host\":%zu,\"state_bytes_to_gpu\":%zu,\"state_evictions\":%ld,\"state_reloads\":%ld,\"state_sync_waits\":%ld,\"state_sync_wait_s\":%.4f,"
             "\"pages_to_disk\":%ld,\"pages_from_disk\":%ld,\"bytes_to_disk\":%zu,\"bytes_from_disk\":%zu,\"disk_write_s\":%.4f,\"disk_read_s\":%.4f,"
             "\"disk_pages_in_use\":%d,\"host_copies_dropped\":%ld,\"host_pages_in_use\":%d}",
             t.xfer_s, t.xfer_batches, t.stall_s, t.stalls, t.host_wait_s, t.host_waits, t.bytes_to_host, t.bytes_to_gpu, s.bytes_d2h, s.bytes_h2d, s.evictions, s.reloads, s.sync_waits, s.sync_wait_s,
             t.pages_to_disk, t.pages_from_disk, t.bytes_to_disk, t.bytes_from_disk, t.disk_write_s, t.disk_read_s, t.disk_pages_in_use, t.host_copies_dropped, t.host_pages_in_use);
    return b;
}

// Host/GPU boundary counters, flat JSON (see engine.h). Counters only.
std::string Engine::io_report() const {
    const Native & n = *native_;
    const native::cuda::GpuIoStats g = n.gpu->io_stats();     // any model (gpu_model.h)
    const auto & t = n.gpu->kv_tier();
    const auto & s = n.gpu->state_stats();
    const native::cuda::GraphStats & gs = native::cuda::graph_stats();
    char b[2048];
    snprintf(b, sizeof b,
             "{\"engine_enqueue_s\":%.6f,\"engine_host_prep_s\":%.6f,\"engine_readback_s\":%.6f,\"h2d_input_bytes\":%zu,"
             "\"argmax_readbacks\":%ld,\"argmax_readback_bytes\":%zu,"
             "\"candidates_readbacks\":%ld,\"candidates_readback_bytes\":%zu,\"candidates_readback_s\":%.6f,"
             "\"logits_readbacks\":%llu,\"logits_readback_bytes\":%llu,\"logits_readback_s\":%.6f,"
             "\"state_to_host_count\":%ld,\"state_to_host_bytes\":%zu,\"state_to_gpu_count\":%ld,\"state_to_gpu_bytes\":%zu,"
             "\"kv_to_host_pages\":%ld,\"kv_to_host_bytes\":%zu,\"kv_to_gpu_pages\":%ld,\"kv_to_gpu_bytes\":%zu,"
             "\"kv_host_wait_s\":%.6f,\"kv_host_waits\":%ld,\"kv_compute_stall_s\":%.6f,\"kv_compute_stalls\":%ld,"
             "\"state_sync_wait_s\":%.6f,\"state_sync_waits\":%ld,\"xfer_stream_s\":%.6f,"
             "\"graph_captures\":%ld,\"graph_reuses\":%ld,\"graph_launches\":%ld,\"graph_evictions\":%ld,\"graph_cached\":%ld,\"graph_cached_max\":%ld,"
             "\"graph_capture_s\":%.6f,\"graph_launch_s\":%.6f,\"graph_vram_bytes\":%zu}",
             g.enqueue_s, g.host_prep_s, g.readback_s, g.h2d_input_bytes,
             g.argmax_readbacks, g.argmax_readback_bytes, g.cand_readbacks, g.cand_readback_bytes, g.cand_readback_s,
             (unsigned long long) n.logits_readbacks.load(), (unsigned long long) n.logits_readback_bytes.load(), (double) n.logits_readback_ns.load() * 1e-9,
             s.evictions, s.bytes_d2h, s.reloads, s.bytes_h2d, t.pages_to_host, t.bytes_to_host, t.pages_to_gpu, t.bytes_to_gpu,
             t.host_wait_s, t.host_waits, t.stall_s, t.stalls, s.sync_wait_s, s.sync_waits, t.xfer_s,
             gs.captures, gs.reuses, gs.launches, gs.evictions, gs.cached, gs.cached_max, gs.capture_s, gs.launch_s, gs.vram_bytes);
    return b;
}

std::string Engine::memory_report() const {
    const Native & n = *native_;
    const auto & t = n.gpu->kv_tier();
    const std::string pools = n.gpu->kv_pools_json();
    char b[512];
    snprintf(b, sizeof b, "{\"kv_tiered\":%s,\"evictions\":%ld,\"auto_evictions\":%ld,\"restores\":%ld,\"pages_to_host\":%ld,\"pages_to_gpu\":%ld,\"pages_dropped\":%ld,"
             "\"pages_kept\":%ld,\"pages_hit\":%ld,\"bytes_to_host\":%zu,\"bytes_to_gpu\":%zu,\"host_pages_in_use\":%d,\"host_pinned_bytes\":%zu,\"page_bytes\":%zu}",
             n.gpu->kv_tiered() ? "true" : "false", t.evictions, t.auto_evictions, t.restores, t.pages_to_host, t.pages_to_gpu, t.pages_dropped, t.pages_kept, t.pages_hit,
             t.bytes_to_host, t.bytes_to_gpu, t.host_pages_in_use, n.gpu->kv_host_bytes(), n.gpu->kv_page_bytes());
    std::string r = b;
    if (!pools.empty()) {       // several pools: page_bytes above is one page of each together
        r.pop_back();
        r += ",\"kv_pools\":" + pools + "}";
    }
    const std::string steps = n.gpu->step_stats_json();
    if (!steps.empty()) {
        r.pop_back();
        r += ",\"step_stats\":" + steps + "}";
    }
    return r;
}
bool Engine::kv_tiered() const { return native_->gpu->kv_tiered(); }
Engine::SeqTier Engine::seq_tier(int seq) const {
    const native::cuda::SlotTierStats t = native_->gpu->slot_tier(seq);
    SeqTier r;
    r.kv_evictions = t.kv_evictions; r.kv_restores = t.kv_restores; r.kv_pages_to_host = t.kv_pages_to_host; r.kv_pages_to_gpu = t.kv_pages_to_gpu;
    r.state_evictions = t.state_evictions; r.state_reloads = t.state_reloads;
    return r;
}
void Engine::tier_unit_bytes(size_t * kv_page, size_t * state) const { *kv_page = native_->gpu->kv_page_bytes(); *state = native_->gpu->state_bytes(); }
bool Engine::kv_fits(const std::vector<int> & seqs, const std::vector<int> & new_positions) const { return native_->gpu->kv_step_fits(seqs, new_positions); }
int64_t Engine::kv_free_positions() const { return (int64_t) native_->gpu->kv_pages_free() * native_->page_len; }

bool Engine::candidates(int i, int k, std::vector<Token> * ids, std::vector<float> * vals) const {
    Native & n = *native_;
    static const bool on = !(getenv("HOUSHO_GPU_SAMPLING") && atoi(getenv("HOUSHO_GPU_SAMPLING")) == 0);
    if (!on || i < 0 || i >= (int) n.out_row.size() || n.out_row[i] < 0) return false;
    const int32_t * r = n.gpu->candidates(n.out_row[i], k);
    if (!r) return false;
    const int cap = GpuModel::kCandCap;
    ids->assign(r + 1, r + 1 + r[0]);
    vals->resize(r[0]);
    std::memcpy(vals->data(), r + 1 + cap, (size_t) r[0] * 4);
    return true;
}

const float * Engine::logits(int i) const {
    Native & n = *native_;
    if (i < 0 || i >= (int) n.out_row.size() || n.out_row[i] < 0) return nullptr;
    std::vector<float> & row = n.logits[n.out_row[i]];
    if (row.empty()) {
        row.resize(n_vocab_);
        const auto t0 = std::chrono::steady_clock::now();
        n.gpu->read_logits(n.out_row[i], row.data());
        n.logits_readback_ns += (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
        n.logits_readbacks++;
        n.logits_readback_bytes += (uint64_t) n_vocab_ * 4;
    }
    return row.data();
}

void Engine::seq_copy(int src, int dst) {
    GpuModel & gpu = *native_->gpu;
    if (gpu.position(dst) != 0 || gpu.resident(dst) || gpu.on_host(dst)) gpu.release(dst);
    if (gpu.position(src) == 0) return; // nothing to share yet
    gpu.fork(src, dst);                 // pages and the state snapshot are shared, copied on write
    if (native_->kv_check) gpu.kv_check();
}

void Engine::seq_save(int seq, const std::string & path) const { native_->gpu->kv_save(seq, path); }
int Engine::seq_load(int seq, const std::string & path) {
    GpuModel & gpu = *native_->gpu;
    if (gpu.position(seq) != 0 || gpu.resident(seq) || gpu.on_host(seq)) gpu.release(seq);
    gpu.kv_load(seq, path);
    if (native_->kv_check) gpu.kv_check();
    return gpu.position(seq);
}

void Engine::seq_remove(int seq) {
    native_->gpu->release(seq);
    if (native_->kv_check) native_->gpu->kv_check();
}

int Engine::seq_pos_max(int seq) const { return native_->gpu->position(seq) - 1; }

size_t Engine::seq_state_bytes(int seq) const {
    const GpuModel & gpu = *native_->gpu;
    // the positional pages the sequence holds (with Muse's ring: every position in the pool of the full layers, the
    // window in the pool of the sliding layers), not positions times the bytes of a page of all layers
    return gpu.state_bytes() + gpu.kv_slot_bytes(seq);
}

std::map<std::string, size_t> Engine::memory_breakdown() const {
    std::map<std::string, size_t> out;
    for (const auto & kv : native_->gpu->vram().bytes) {
        const std::string & name = kv.first;
        const char * kind = name.rfind("weights", 0) == 0 ? "model" : name.rfind("compute", 0) == 0 ? "compute" : "context";
        out[std::string("CUDA0.") + kind] += kv.second;
    }
    return out;
}

}  // namespace housho
