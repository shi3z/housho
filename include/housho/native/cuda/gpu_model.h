// The boundary between the engine adapter (src/inference/engine_native.cpp) and a model on the GPU.
//
// One implementation per GGUF architecture; make_gpu_model() reads `general.architecture` and picks it:
//   qwen4exp      QwenGpu  (model.h)       recurrent state + positional pages
//   muse-glimmer  MuseGpu  (muse_model.h)  positional pages only (no recurrent state)
// The interface is exactly what the adapter calls. Nothing here is on a kernel path: one virtual call per engine
// method, no change to what a model launches.
//
// Models without recurrent state ("stateless": only positional rows per sequence). The seat / state methods keep a
// well-defined neutral meaning, so that the scheduler's seat logic switches itself off:
//   has_state()            false
//   resident(slot)         false   ("has a state on the GPU": there is none to have)
//   on_host(slot)          false   ("has a state in host memory")
//   state_buffers_free()   n_slots (nothing can run out; Engine::state_free())
//   state_bytes()          0
//   state_stats()          all zero, for ever
//   evict_state(slot)      does nothing
//   slot_tier(slot)        state_evictions = state_reloads = 0; the positional counters are real
//   prefetch_if_free(slot) concerns positional pages only
// and the adapter reports Engine::state_seats() = 0 whatever HOUSHO_STATE_SEATS says (it warns once and ignores it).
// A stateless model is a class of its own; it must not reuse a state arena with states of size 0 (see muse_model.h).
#pragma once

#include "housho/native/cuda/kv.h"
#include "housho/native/gguf.h"

#include <stdexcept>
#include <cstdint>
#include <map>
#include <memory>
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

// Host/GPU boundary counters of a model, cumulative (Engine::io_report). Counters only: a time is what the host
// thread saw around a call that blocks anyway.
struct GpuIoStats {
    double enqueue_s = 0;       // host time of the steps up to their last launch (host_prep_s included)
    double host_prep_s = 0;     // ... of it: preparing the input uploads
    double readback_s = 0;      // host time blocked in the step's readback (mostly the wait for the GPU to finish the step)
    size_t h2d_input_bytes = 0; // embedding rows and indexes uploaded by the steps
    long argmax_readbacks = 0, cand_readbacks = 0;
    size_t argmax_readback_bytes = 0, cand_readback_bytes = 0;
    double cand_readback_s = 0; // candidate kernel + its blocking copy
};

class GpuModel {
  public:
    virtual ~GpuModel() = default;

    virtual int n_vocab() const = 0;
    // Whether a sequence carries recurrent state besides its positional rows (see the neutral semantics above).
    virtual bool has_state() const = 0;
    // Positions the sequence in `slot` holds (its next token goes to this position).
    virtual int position(int slot) const = 0;

    // One step. A slot may appear several times in a row: its tokens are evaluated in order in this one step (prompt
    // evaluation), with bitwise the result of feeding them in separate steps. want: per token, whether its output is
    // needed (empty: all); argmax and logits hold the wanted tokens only, in order.
    virtual void decode(const std::vector<int32_t> & tokens, const std::vector<int> & slots, const std::vector<char> & want, std::vector<int32_t> * argmax,
                        std::vector<float> * logits = nullptr) = 0;
    // dst must be empty. Positional pages are shared (copied on write); a recurrent state, if any, likewise.
    virtual void fork(int src, int dst) = 0;
    virtual void release(int slot) = 0;
    virtual void synchronize() = 0;

    // Tiers. evict: everything of the sequence, GPU -> host (asynchronous). prefetch: host -> GPU, evicting others as a
    // step would. prefetch_if_free: only if what is free now suffices; returns whether the sequence is on the GPU (or on
    // its way) afterwards.
    virtual void evict(int slot) = 0;
    virtual void evict_state(int slot) = 0;      // the recurrent state only; stateless: nothing
    virtual void prefetch(int slot) = 0;
    virtual bool prefetch_if_free(int slot) = 0;
    virtual bool resident(int slot) const = 0;   // has a state in a GPU buffer; stateless: false
    virtual bool on_host(int slot) const = 0;    // has a state in host memory; stateless: false
    virtual int state_buffers_free() const = 0;  // stateless: n_slots
    virtual size_t state_bytes() const = 0;      // per sequence; stateless: 0
    virtual const StateStats & state_stats() const = 0;
    virtual SlotTierStats slot_tier(int slot) const = 0;

    // Positional pages (every pool of the model together).
    // Embeddings computed outside the model (an image): token n_vocab <= base + i stands for row i of `rows`
    // ([n][n_embd], entering the first layer as they are). May be called from any thread. False: not supported.
    virtual bool set_external_rows(int32_t base, std::vector<float> rows) { (void) base, (void) rows; return false; }
    virtual void kv_save(int, const std::string &) const { throw std::runtime_error("this model cannot save a sequence to disk"); }   // positional rows to a file
    virtual void kv_load(int, const std::string &) { throw std::runtime_error("this model cannot load a sequence from disk"); }
    virtual void kv_privatize(int slot) = 0;     // load tests: private copies of every page the slot shares
    virtual void kv_check() const = 0;           // bookkeeping invariants (throws); for tests
    virtual const KvTierStats & kv_tier() const = 0;
    // Whether a step with these sequences and that many new positions each can have its pages (exact: decode() refuses
    // the step otherwise).
    virtual bool kv_step_fits(const std::vector<int> & slots, const std::vector<int> & new_positions) const = 0;
    virtual bool kv_tiered() const = 0;
    virtual size_t kv_host_bytes() const = 0;
    virtual size_t kv_page_bytes() const = 0;    // bytes of one page of 64 positions (all layers)
    // Pages of 64 positions (all layers) that can still be appended. A model with several pools (Muse with
    // HOUSHO_MUSE_KV_RING=1): the pool of the full layers when the window pool was sized for every slot, else the
    // smaller count (see MuseGpu::kv_pages_free).
    virtual int kv_pages_free() const = 0;
    // Bytes of positional pages the sequence references now (a page shared with other sequences counts in full).
    // Default: every position of the sequence in pages of kv_page_bytes().
    virtual size_t kv_slot_bytes(int slot) const { return ((size_t) position(slot) + 63) / 64 * kv_page_bytes(); }
    // JSON object describing the pools ("" when there is only the one kv_page_bytes() describes).
    virtual std::string kv_pools_json() const { return ""; }
    virtual std::string step_stats_json() const { return ""; }

    // Logits of the row-th output of the last decode (device -> host, synchronous).
    virtual void read_logits(int row, float * dst) = 0;
    // Sampling candidates of output row `row` of the last step: [count, ids[kCandCap], float bits[kCandCap]], at
    // least the k (<= kCandK) largest logits, unordered. nullptr when unavailable: read the logits instead.
    static constexpr int kCandK = 128, kCandCap = 512;
    virtual const int32_t * candidates(int row, int k) = 0;

    virtual VramReport vram() const = 0;
    virtual GpuIoStats io_stats() const = 0;
};

// What the adapter must know before the model exists (to size its options), from the file alone.
struct GpuModelTraits {
    std::string architecture;
    bool has_state = true;
    bool implemented = false;                // make_gpu_model() returns a model that runs
    size_t kv_bytes_per_position = 0;        // positional rows of one position, all layers: sizes the page pool and the host and disk tiers
    // tokens that end generation, besides the vocabulary's EOS: by name (looked up in the vocabulary) and by id
    std::vector<std::string> eog_tokens;
    std::vector<int32_t> eog_ids;
};
// Throws std::runtime_error naming the architecture when no native model exists for it.
GpuModelTraits gpu_model_traits(const Gguf & g);

// The model for the file's `general.architecture`. Throws std::runtime_error for an unknown architecture.
std::unique_ptr<GpuModel> make_gpu_model(const Gguf & g, const EngineOptions & o);

} // namespace housho::native::cuda
