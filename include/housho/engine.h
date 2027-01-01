// Engine: the one model instance of the process.
//
// Two implementations of this interface exist, chosen at build time:
//   src/inference/engine.cpp         the old backend (llama.cpp, built from the qwen4exp branch); library `housho`
//   src/inference/engine_native.cpp  the native CUDA engine of src/native, with its own tokenizer; library
//                                    `housho_rt_native`, which links no llama.cpp or GGML code
// The engine is not thread safe: only the scheduler thread decodes. Tokenisation and detokenisation are const and
// may be called from any thread.
#pragma once

#include "housho/types.h"

#include <map>
#include <string>
#include <vector>

struct llama_model;
struct llama_context;
struct llama_vocab;

namespace housho {

class ChatFormat;

struct EngineConfig {
    std::string model_path;
    int  n_ctx        = 65536;   // KV cells: shared by all sequences when kv_unified, split evenly otherwise
    int  n_batch      = 2048;    // most tokens accepted by one decode call
    int  n_ubatch     = 512;     // most tokens of one physical forward pass
    int  n_seq_max    = 64;      // most live sequences (agents plus parked prefix snapshots)
    bool kv_unified   = true;    // one attention buffer for all sequences: forks share KV cells by reference
    int  n_gpu_layers = 999;
    int  n_threads    = 8;
    bool quiet        = true;    // drop backend log lines below warning level
};

class Engine {
public:
    explicit Engine(const EngineConfig & cfg);
    ~Engine();
    Engine(const Engine &) = delete;
    Engine & operator=(const Engine &) = delete;

    const EngineConfig & config() const { return cfg_; }
    int n_vocab() const { return n_vocab_; }
    int n_ctx_seq() const;                       // cells one sequence may use
    // Token base + i (base >= n_vocab) stands for row i of `rows`, an image's embeddings. False: not supported.
    bool set_external_rows(Token base, std::vector<float> rows);
    bool is_eog(Token t) const;

    // add_special: the text is the beginning of a sequence; a vocabulary that asks for a begin-of-text token (Muse
    // Glimmer) gets it in front, unless the text already starts with it. Callers tokenize a sequence in fragments, so
    // the default is false; the chat format of such a model writes the token into the system turn as text.
    std::vector<Token> tokenize(const std::string & text, bool add_special = false, bool parse_special = true) const;
    // The model family: `general.architecture` of the file, its chat format (housho/chat_format.h) and the sampling
    // that is the default for the family: Muse Glimmer's is what its file recommends (`general.sampling.*`:
    // temperature 1.0, top_p 0.95, top_k 64); the old model's is what the runtime always used (greedy, top_p 1,
    // top_k 64), whatever its file says.
    const std::string & architecture() const { return arch_; }
    const ChatFormat & chat() const { return *chat_; }
    struct Sampling {
        float temperature = 0.0f, top_p = 1.0f;
        int top_k = 64;
    };
    Sampling default_sampling() const { return sampling_; }
    std::string piece(Token t, bool special = true) const;
    std::string detokenize(const std::vector<Token> & toks, bool special = true) const;

    // ---- decode (scheduler thread only) ----
    struct Item {
        Token   token;
        int32_t pos;
        int32_t seq;
        bool    want_logits;
    };
    // Returns 0 on success, 1 when no KV slot was found (state unchanged), <0 on error.
    int decode(const std::vector<Item> & items);
    // Logits of the i-th item of the last decode (must have had want_logits).
    const float * logits(int i) const;
    // Greedy choice of the i-th item of the last decode when the backend computed it itself (the native engine
    // does, on the GPU, so that greedy decoding reads no logits back); -1 otherwise.
    Token argmax(int i) const;
    // Sampling candidates of the i-th item of the last decode: at least the k largest logits with their token ids,
    // in no particular order. False when the backend cannot provide them (use logits()). Call from one thread at a
    // time until it has returned once for the step; afterwards it only reads.
    bool candidates(int i, int k, std::vector<Token> * ids, std::vector<float> * vals) const;

    // ---- sequence memory (scheduler thread only) ----
    void seq_copy(int src, int dst);             // dst becomes a copy of src (attention KV, indexer keys, recurrent state)
    void seq_remove(int seq);
    // A sequence's positional memory to a file and back into an empty sequence (Muse: no recurrent state). seq_load returns the position.
    void seq_save(int seq, const std::string & path) const;
    int  seq_load(int seq, const std::string & path);
    int  seq_pos_max(int seq) const;
    size_t seq_state_bytes(int seq) const;
    // Positions the shared KV pool can still take (scheduler thread); a very large number when the backend has no
    // such pool.
    int64_t kv_free_positions() const;
    // Whether the sequences can be on the GPU together after new_positions[i] more positions of seqs[i] (native
    // engine: exact, counting what evicting other sequences to the host tier would free; otherwise true).
    bool kv_fits(const std::vector<int> & seqs, const std::vector<int> & new_positions) const;
    bool kv_tiered() const;                  // positional pages can go to host memory and come back
    void prefetch(int seq);                  // native engine with a host tier: bring a sequence's state back ahead of its step
    bool prefetch_if_free(int seq);          // the same, only into GPU pages that are free now (no eviction, no wait); false: not done
    void evict(int seq);                     // host tier: the sequence's pages and state start leaving the GPU (asynchronous)
    // VCM3 (HOUSHO_STATE_SEATS=n, native engine): only n recurrent states are on the GPU at once, the sequences are
    // logical. state_seats() is n (0: every sequence has its state on the GPU, as before): a step may hold at most n
    // distinct sequences. evict_state() sends one state to pinned host memory and leaves the positional pages.
    int  state_seats() const;
    int  state_free() const;                 // state buffers nobody holds now
    void evict_state(int seq);
    // Load tests only, and only while no generation is running: every positional page the sequence shares with
    // another gets a private copy (a GPU copy, no evaluation).
    void privatize(int seq);
    std::string transfer_report() const;     // JSON: transfer timing and disk tier counters (native engine)
    // JSON, flat keys, cumulative since the engine started (take differences); "{}" when the backend has none.
    // Counters only: no synchronisation is added for any of them; a time is what the host thread saw around a call
    // that blocks anyway. Scheduler::stats() says where these lie in the scheduler's own split (scheduler.h).
    //   Inside Engine::decode (subsets of the scheduler's busy_s):
    //     engine_enqueue_s        host time of the step up to its last launch; of it engine_host_prep_s (preparing the
    //                             input uploads), graph_capture_s and graph_launch_s
    //     engine_readback_s       host time blocked in the step's one readback = the wait for the GPU to finish the
    //                             step plus the copy of argmax_readback_bytes (4 bytes per output row)
    //     h2d_input_bytes         embedding rows and indexes uploaded by the steps
    //     argmax_readbacks/_bytes the greedy choice of every output row, one copy per step
    //     kv_host_wait_s, kv_compute_stall_s, state_sync_wait_s   transfer waits (see transfer_report)
    //   After Engine::decode (inside the scheduler's post_step_s):
    //     candidates_readbacks/_bytes/_s   sampling candidates of all output rows, one copy per step that samples
    //     logits_readbacks/_bytes/_s       whole-vocabulary rows read by Engine::logits (one copy per row)
    //   Transfers between GPU and host tier (asynchronous, on the transfer stream; counts and bytes):
    //     state_to_host_count/_bytes, state_to_gpu_count/_bytes, kv_to_host_pages/_bytes, kv_to_gpu_pages/_bytes,
    //     xfer_stream_s (time the transfer stream spent copying; overlaps computation)
    //   Step graphs (process-wide): graph_captures, graph_reuses, graph_launches, graph_evictions, graph_cached,
    //     graph_cached_max, graph_capture_s, graph_launch_s, graph_vram_bytes
    std::string io_report() const;
    // What moved between the GPU and the host tier for one sequence slot, cumulative since the engine started
    // (never reset: take differences). Zeros when the backend has no host tier. Measurement only.
    struct SeqTier {
        long kv_evictions = 0, kv_restores = 0, kv_pages_to_host = 0, kv_pages_to_gpu = 0, state_evictions = 0, state_reloads = 0;
    };
    SeqTier seq_tier(int seq) const;
    void tier_unit_bytes(size_t * kv_page, size_t * state) const;   // bytes of one positional page and of one recurrent state
    std::string memory_report() const;       // JSON: host tier counters (native engine)       // serialized size of one sequence's state

    std::map<std::string, size_t> memory_breakdown() const;   // backend buffers by device, bytes

    llama_context * raw_context() { return ctx_; }
    const llama_model * raw_model() const { return model_; }

private:
    EngineConfig cfg_;
    llama_model * model_ = nullptr;
    llama_context * ctx_ = nullptr;
    const llama_vocab * vocab_ = nullptr;
    int n_vocab_ = 0;
    struct Batch;
    Batch * batch_ = nullptr;
    struct Native;
    Native * native_ = nullptr;
    std::string arch_;
    ChatFormat * chat_ = nullptr;        // owned
    Sampling sampling_;
};

}  // namespace housho
