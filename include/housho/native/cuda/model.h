// Qwen3.8 Flash Next on the GPU: the whole decode step for a batch of sequences.
// Model-specific static execution path: the layers are launched in order from host code,
// no graph is built or interpreted. All tensors of a step stay on the GPU; the host
// supplies per token the embedding row and the per-layer-embedding rows (gathered from the
// mapped file) and receives the chosen token (and the logits only when asked).
//
// A sequence lives in a slot: recurrent state by value per slot, positional rows through
// the slot's page table (shared after a fork, copied on write).
#pragma once

#include "housho/native/cuda/gpu_model.h"
#include "housho/native/cuda/kv.h"
#include "housho/native/cuda/layer.h"

#include <map>
#include <string>
#include <vector>

namespace housho::native::cuda {

class QwenGpu final : public GpuModel {
  public:
    // n_layers < 0: all layers. kv_pages: physical pages of 64 positions in the pool.
    QwenGpu(const Gguf & g, int max_tokens, int n_slots, int max_positions, int kv_pages, int n_layers = -1);
    QwenGpu(const Gguf & g, const EngineOptions & o);
    ~QwenGpu() override;
    QwenGpu(const QwenGpu &) = delete;
    QwenGpu & operator=(const QwenGpu &) = delete;

    const QwenConfig & config() const { return c_; }
    int n_vocab() const override { return c_.n_vocab; }
    bool has_state() const override { return true; }
    int position(int slot) const override { return pos_[slot]; }

    // One token for each of the given (distinct) slots. argmax: greedy choice per token.
    // logits: when not null, receives [T][vocab] (a large readback, for tests).
    void step(const std::vector<int32_t> & tokens, const std::vector<int> & slots, std::vector<int32_t> * argmax, std::vector<float> * logits = nullptr);
    // The general form. A slot may appear several times in a row: its tokens are evaluated
    // in order in this one step (prompt evaluation), with bitwise the result of feeding
    // them in separate steps. want: per token, whether its output is needed (empty: all);
    // argmax and logits hold the wanted tokens only, in order. Outputs per step are limited
    // to max_outputs (EngineOptions), tokens to max_tokens.
    void decode(const std::vector<int32_t> & tokens, const std::vector<int> & slots, const std::vector<char> & want, std::vector<int32_t> * argmax,
                std::vector<float> * logits = nullptr) override;
    // dst must be empty. Positional rows: the page table is copied, pages are shared.
    // Recurrent state: dst refers to the same state buffer, an immutable snapshot while it
    // is shared; whichever sequence steps first gets a private copy before its update.
    void fork(int src, int dst) override;
    void release(int slot) override;
    void synchronize() override;

    // Virtual recurrent state. A slot's state is in a GPU buffer, in pinned host memory,
    // or nowhere yet (a new sequence). step() makes the states of its batch resident,
    // evicting the least recently used states of other slots when no buffer is free; a
    // scheduler does better by calling these ahead of time. Transfers run on their own
    // stream and are ordered against the compute stream with events.
    void evict(int slot) override;     // GPU -> pinned host memory, asynchronous
    void evict_state(int slot) override;   // the recurrent state only
    int state_bufs() const { return n_bufs_; }
    void prefetch(int slot) override;  // host -> GPU, asynchronous; evicts as step() does if needed
    // The same, but only if the free GPU pages suffice now: evicts no positional page and waits for none. Returns
    // whether the sequence's pages are on the GPU (or on their way) afterwards.
    bool prefetch_if_free(int slot) override;
    void kv_poll();           // collect transfer timings that have completed
    void kv_privatize(int slot) override;   // load tests: private copies of every positional page the slot shares
    bool resident(int slot) const override { return sbuf_[slot] >= 0; }
    bool on_host(int slot) const override { return host_[slot] != nullptr; }
    int state_buffers_free() const override { return (int) free_bufs_.size(); }
    size_t state_bytes() const override { return state_bytes_; }
    bool state_is_f16() const { return state_f16_; }
    const StateStats & state_stats() const override { return sstats_; }
    SlotTierStats slot_tier(int slot) const override;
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
    void read_logits(int row, float * dst) override;
    // Sampling candidates of output row `row` of the last step: [count, ids[kCandCap], float bits[kCandCap]], at
    // least the k (<= kCandK) largest logits, unordered. nullptr when unavailable: read the logits instead.
    const int32_t * candidates(int row, int k) override;
    int kv_pages_free() const override;
    void kv_check() const override;      // page bookkeeping invariants (throws); for tests
    const KvTierStats & kv_tier() const override;
    int kv_room_for(const std::vector<int> & slots) const;   // pages a step with these slots can allocate (host tier aware)
    // Whether a step with these sequences and that many new positions each can have its pages (exact; decode() refuses the step otherwise).
    bool kv_step_fits(const std::vector<int> & slots, const std::vector<int> & new_positions) const override;
    bool kv_tiered() const override;
    size_t kv_host_bytes() const override;
    size_t kv_page_bytes() const override;
    VramReport vram() const override;
    GpuIoStats io_stats() const override {
        GpuIoStats r;
        r.enqueue_s = enqueue_seconds, r.host_prep_s = host_prep_seconds, r.readback_s = readback_seconds, r.h2d_input_bytes = h2d_input_bytes;
        r.argmax_readbacks = argmax_readbacks, r.cand_readbacks = cand_readbacks, r.argmax_readback_bytes = argmax_readback_bytes, r.cand_readback_bytes = cand_readback_bytes;
        r.cand_readback_s = cand_readback_seconds;
        return r;
    }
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
