// Qwen3.8 Flash Next on the GPU: the whole decode step for a batch of sequences.
// Model-specific static execution path: the layers are launched in order from host code,
// no graph is built or interpreted. All tensors of a step stay on the GPU; the host
// supplies per token the embedding row and the per-layer-embedding rows (gathered from the
// mapped file) and receives the chosen token (and the logits only when asked).
//
// A sequence lives in a slot: recurrent state by value per slot, positional rows through
// the slot's page table (shared after a fork, copied on write).
#pragma once

#include "housho/native/cuda/kv.h"
#include "housho/native/cuda/layer.h"

#include <map>
#include <string>
#include <vector>

namespace housho::native::cuda {

struct VramReport {
    std::map<std::string, size_t> bytes; // by category
    size_t total() const;
    std::string table() const; // GiB
};

struct EngineOptions {
    int max_tokens = 1;     // tokens (= sequences) per step
    int n_slots = 1;        // logical sequences (agents): page table, position, token window
    int n_state_bufs = 0;   // recurrent states that can be on the GPU at once; 0: n_slots
    // VCM3: a state that must make room leaves alone (its positional pages stay where they are; the page pool has its
    // own pressure handling), and prefetch_if_free() never pushes another state out. false: as before.
    bool state_evict_alone = false;
    int max_positions = 256;
    int kv_pages = 16;      // physical pages of 64 positions
    bool kv_poison = false; // test only: unwritten positional rows hold NaN (see KvManager::set_poison)
    int kv_host_pages = 0;  // pages of pinned host memory that positional pages can be evicted to (0: no host tier)
    int kv_disk_pages = 0;  // pages of a file that host pages can move to when host memory is full (0: no disk tier)
    std::string kv_disk_path;
    int n_layers = -1;      // < 0: all
    int max_outputs = 0;    // tokens per step whose logits are computed; 0: max_tokens
    int state_f16 = -1;     // delta-net matrices stored as float16; < 0: HOUSHO_GDN_STATE (f16 | f32), default f16
    bool state_sim = false; // experiments: per-slot rounding of a float32 state (see RecState::sim)
    // Embedding rows (token embedding and the 16 per-layer-embedding rows of a token):
    //   0  decoded to float32 on the host, uploaded from pageable memory (the first version)
    //   1  uploaded as stored (Q8_0 / IQ4_NL bytes) from pinned memory, decoded on the GPU
    //   2  as 1, with a direct-mapped cache of per-layer-embedding rows on the GPU and one
    //      upload per distinct row of a step
    // < 0: HOUSHO_EMB_MODE, default 1 (measured: the cache saves 11% of 264 KiB per step at
    // 64 sequences and costs more host time than it saves). All modes give the same values.
    int emb_mode = -1;
    int ple_cache_log2 = 18; // rows in the GPU cache (90 bytes each)
};

struct StateStats {
    long private_copies = 0, evictions = 0, reloads = 0, zero_inits = 0, forks = 0;
    size_t bytes_d2d = 0, bytes_d2h = 0, bytes_h2d = 0;
    size_t host_pinned_bytes = 0; // pinned host memory allocated for evicted states
    // HOUSHO_STATE_XFER_SYNC=1 (comparison only): every state transfer is waited for where it is started; the time waited
    long sync_waits = 0;
    double sync_wait_s = 0;
};

// What moved between the tiers for one sequence slot, cumulative (see KvSlotStats). Measurement only.
struct SlotTierStats {
    long kv_evictions = 0, kv_restores = 0, kv_pages_to_host = 0, kv_pages_to_gpu = 0;
    long state_evictions = 0, state_reloads = 0;    // the recurrent state of the sequence (state_bytes each)
};

class QwenGpu {
  public:
    // n_layers < 0: all layers. kv_pages: physical pages of 64 positions in the pool.
    QwenGpu(const Gguf & g, int max_tokens, int n_slots, int max_positions, int kv_pages, int n_layers = -1);
    QwenGpu(const Gguf & g, const EngineOptions & o);
    ~QwenGpu();
    QwenGpu(const QwenGpu &) = delete;
    QwenGpu & operator=(const QwenGpu &) = delete;

    const QwenConfig & config() const { return c_; }
    int position(int slot) const { return pos_[slot]; }

    // One token for each of the given (distinct) slots. argmax: greedy choice per token.
    // logits: when not null, receives [T][vocab] (a large readback, for tests).
    void step(const std::vector<int32_t> & tokens, const std::vector<int> & slots, std::vector<int32_t> * argmax, std::vector<float> * logits = nullptr);
    // The general form. A slot may appear several times in a row: its tokens are evaluated
    // in order in this one step (prompt evaluation), with bitwise the result of feeding
    // them in separate steps. want: per token, whether its output is needed (empty: all);
    // argmax and logits hold the wanted tokens only, in order. Outputs per step are limited
    // to max_outputs (EngineOptions), tokens to max_tokens.
    void decode(const std::vector<int32_t> & tokens, const std::vector<int> & slots, const std::vector<char> & want, std::vector<int32_t> * argmax,
                std::vector<float> * logits = nullptr);
    // dst must be empty. Positional rows: the page table is copied, pages are shared.
    // Recurrent state: dst refers to the same state buffer, an immutable snapshot while it
    // is shared; whichever sequence steps first gets a private copy before its update.
    void fork(int src, int dst);
    void release(int slot);
    void synchronize();

    // Virtual recurrent state. A slot's state is in a GPU buffer, in pinned host memory,
    // or nowhere yet (a new sequence). step() makes the states of its batch resident,
    // evicting the least recently used states of other slots when no buffer is free; a
    // scheduler does better by calling these ahead of time. Transfers run on their own
    // stream and are ordered against the compute stream with events.
    void evict(int slot);     // GPU -> pinned host memory, asynchronous
    void evict_state(int slot);   // the recurrent state only
    int state_bufs() const { return n_bufs_; }
    void prefetch(int slot);  // host -> GPU, asynchronous; evicts as step() does if needed
    // The same, but only if the free GPU pages suffice now: evicts no positional page and waits for none. Returns
    // whether the sequence's pages are on the GPU (or on their way) afterwards.
    bool prefetch_if_free(int slot);
    void kv_poll();           // collect transfer timings that have completed
    void kv_privatize(int slot);   // load tests: private copies of every positional page the slot shares
    bool resident(int slot) const { return sbuf_[slot] >= 0; }
    bool on_host(int slot) const { return host_[slot] != nullptr; }
    int state_buffers_free() const { return (int) free_bufs_.size(); }
    size_t state_bytes() const { return state_bytes_; }
    bool state_is_f16() const { return state_f16_; }
    const StateStats & state_stats() const { return sstats_; }
    SlotTierStats slot_tier(int slot) const;
    void set_state_sim(const std::vector<int> & mode_of_slot); // state_sim only
    size_t h2d_input_bytes = 0; // embedding rows (and their indexes) uploaded by step() so far
    double host_prep_seconds = 0; // host time of step() spent preparing those uploads
    double enqueue_seconds = 0;   // host time of step() up to the last launch (preparation included)
    double readback_seconds = 0;  // host time of step() waiting in the readback for the GPU to finish
    // Readbacks of the token choice (counters only). The argmax of every output row comes back in the one readback
    // of step() (its time is readback_seconds: mostly the wait for the GPU to finish the step, not the copy). The
    // candidates of every output row come back in one copy on the first candidates() call after a step.
    long argmax_readbacks = 0, cand_readbacks = 0;
    size_t argmax_readback_bytes = 0, cand_readback_bytes = 0;
    double cand_readback_seconds = 0;   // launch of the candidate kernel + the blocking copy, as the host sees it
    long ple_refs = 0, ple_cache_hits = 0, ple_rows_uploaded = 0;
    void set_emb_mode(int m);
    int emb_mode() const { return emb_mode_; }
    double ple_table_in_ram() const; // fraction of the table's pages in the page cache

    // Logits of the row-th output of the last decode (device -> host, synchronous).
    void read_logits(int row, float * dst);
    // Sampling candidates of output row `row` of the last step: [count, ids[kCandCap], float bits[kCandCap]], at
    // least the k (<= kCandK) largest logits, unordered. nullptr when unavailable: read the logits instead.
    static constexpr int kCandK = 128, kCandCap = 512;
    const int32_t * candidates(int row, int k);
    int kv_pages_free() const;
    void kv_check() const;      // page bookkeeping invariants (throws); for tests
    const KvTierStats & kv_tier() const;
    int kv_room_for(const std::vector<int> & slots) const;   // pages a step with these slots can allocate (host tier aware)
    // Whether a step with these sequences and that many new positions each can have its pages (exact; decode() refuses the step otherwise).
    bool kv_step_fits(const std::vector<int> & slots, const std::vector<int> & new_positions) const;
    bool kv_tiered() const;
    size_t kv_host_bytes() const;
    size_t kv_page_bytes() const;
    VramReport vram() const;
    const KvManager & kv() const { return *kv_; }
    double load_seconds = 0;

  private:
    const Gguf & g_;
    QwenConfig c_;
    int max_tokens_, n_slots_, n_layers_;
    void init(const EngineOptions & o);
    int acquire_buf(const std::vector<int> * keep);
    void unref_buf(int b);
    void make_resident(int slot, const std::vector<int> * keep);
    void sync0(int b);
    char * arena_ = nullptr;
    size_t state_bytes_ = 0;
    int n_bufs_ = 0;
    bool state_f16_ = true, state_sim_ = false, state_evict_alone_ = false, xfer_sync_ = false;
    void xfer_wait();
    bool sharer_fix_ = true;
    std::vector<int> sbuf_, ref_, free_bufs_, sim_mode_;
    std::vector<void *> host_, free_host_;
    std::vector<void *> buf_event_; // cudaEvent_t per buffer: its last transfer
    std::vector<char> buf_wait_;
    std::vector<long> last_used_;
    long clock_ = 0;
    void * xfer_ = nullptr;    // cudaStream_t
    void * ev0_ = nullptr;     // cudaEvent_t
    int * d_sbuf_ = nullptr, *d_sim_ = nullptr;
    int max_outputs_ = 0;
    int *d_run_start_ = nullptr, *d_run_len_ = nullptr, *d_run_buf_ = nullptr, *d_want_ = nullptr;
    float * d_res_out_ = nullptr;
    StateStats sstats_;
    std::vector<long> slot_state_evictions_, slot_state_reloads_;
    int emb_mode_ = 1, ple_heads_ = 0;
    size_t embd_row_ = 0, ple_row_ = 0, cache_rows_ = 0;
    uint8_t *h_embd_ = nullptr, *h_rows_ = nullptr, *d_embd_raw_ = nullptr, *d_rows_ = nullptr, *d_cache_ = nullptr;
    int *h_idx_ = nullptr, *h_inst_ = nullptr, *d_idx_ = nullptr, *d_inst_ = nullptr;
    float * d_iq4_ = nullptr;
    std::vector<uint64_t> cache_tag_;
    std::vector<long> cache_step_;
    long step_id_ = 0;
    struct Layer {
        bool rec = false, ple = false;
        RecLayerW rw;
        AttnLayerW aw;
        RecState st;
        PleW pw;
        PleState pst;
    };
    std::vector<Layer> layers_;
    MixerW head_;
    Q6Mat out_;
    LayerWs ws_;
    AttnWs aws_;
    KvManager * kv_ = nullptr;
    std::vector<int> pos_;
    std::vector<std::vector<int32_t>> window_; // last ngram-1 tokens of each slot
    float *d_emb_ = nullptr, *d_ple_ = nullptr, *d_res_ = nullptr, *d_logits_ = nullptr;
    int *d_slots_ = nullptr, *d_pos_ = nullptr, *d_argmax_ = nullptr, *d_cand_ = nullptr;
    std::vector<int32_t> cand_host_;
    int last_n_out_ = 0;
    bool cand_ready_ = false;
    size_t io_bytes_ = 0;
};

} // namespace housho::native::cuda
