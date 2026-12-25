// Muse Glimmer 1.5 (text) on the GPU: weights as stored (Q4_K), 52 blocks, output head; a step of rows from several
// sequences following the conventions of QwenGpu::decode (a slot's tokens are consecutive in a step and are evaluated
// in order: a prompt run).
//
// A sequence of this model is positional rows only: K and V of every layer through the slot's page table. There is
// no recurrent state: nothing of QwenGpu's state arena, state buffers, seats or private state copies belongs here,
// and none of it must be reused with a state size of 0 (a zero-byte state would be "evicted" into a zero-byte host
// block and counted as present). The state methods of GpuModel have the neutral meaning documented in gpu_model.h and
// are final here.
//
// Positional memory. A row is the float16 K and V of a layer at a position: 2 heads x 128 x 2 (K, V) x 2 B = 1,024 B.
// The 13 full layers read every position of the sequence; the 39 sliding layers read position s from position p only
// while 0 <= p - s < 2,048 (the attention kernel applies that range itself).
//
// HOUSHO_MUSE_KV_RING=0 (default): ONE KvManager pool; a page holds the rows of all 52 layers of 64 positions
// (53,248 B per position, 3.25 MiB per page), kept for every position of the sequence.
//
// HOUSHO_MUSE_KV_RING=1: TWO KvManager pools with separate page lifetimes.
//   global pool   13 planes (full layers), 13,312 B per position; a sequence holds a page for all of its positions.
//                 Exactly the single pool's behaviour (fork, copy on write, host and file tiers).
//   local pool    39 planes (sliding layers), 39,936 B per position; a window pool (KvManager::set_window, kv.h): after
//                 every step each stepped sequence drops its references to the pages that lie wholly below
//                 length - 2,047, so it holds at most ceil(2,047 / 64) + 1 = 33 pages (84 MB) between steps, whatever
//                 its length ("ring": a bounded live set per sequence, in whole pages; nothing is overwritten in place).
// Ownership rules (the precise statement is in kv.h): a page belongs to the slots that reference it, live sequences and
// parked snapshots alike; a trim drops only the trimming slot's reference; the page returns to the free list when the
// last reference is gone and the kernels and transfers that could touch it have completed; a fork or snapshot copies
// the page list and trim point of its source, so it holds what a sequence continuing from that length can read and
// nothing older. Both pools fork, evict and restore together; a slot's length is the same in both.
// A sequence cannot be shortened in either mode (GpuModel has no such operation): going back means forking a snapshot.
// The values computed do not depend on the mode: the kernels read the same rows through another page table.
// Pool sizes with the ring: the byte budget of EngineOptions::kv_pages (pages of all 52 planes) is split so that the
// number of sequences of HOUSHO_MUSE_KV_REF_CTX positions (default: max_positions) is largest; explicit:
// HOUSHO_MUSE_KV_LOCAL_PAGES / HOUSHO_MUSE_KV_GLOBAL_PAGES. The host and file tiers are split in the same proportion.
// Debug: HOUSHO_KV_POISON=1 (unwritten and freed rows are NaN), HOUSHO_MUSE_KV_CHECK=1 (every step first verifies on
// the device that each page-table entry it will read is a held page, and throws otherwise).
//
// The attention kernel streams over the positions (cuda/muse_layer.h): no buffer of the step grows with the context
// length, so a 1-row step over a long context and a 1,024-row prompt chunk use the same fixed workspace.
#pragma once

#include "housho/native/cuda/gpu_model.h"
#include "housho/native/cuda/muse_layer.h"
#include "housho/native/muse.h"

#include <map>
#include <mutex>
#include <string>

namespace housho::native::cuda {

// Page accounting, measured (not computed). Index 0: the global pool (ring off: the only pool), 1: the local pool.
struct MuseKvUsage {
    bool ring = false;
    int window = 0;
    size_t page_bytes[2] = {0, 0};
    int pages_total[2] = {0, 0};
    int pages_free[2] = {0, 0}, pages_pending[2] = {0, 0};     // GPU pages free now / becoming free when an event completes
    int pages_referenced[2] = {0, 0};                          // distinct pages referenced by any slot, on any tier
    long trim_refs_dropped = 0, trim_pages_freed = 0;          // local pool: references dropped by trims; pages they freed
    long trim_pages_reused = 0, trim_pages_reused_by_other = 0; // of the freed pages: handed out again; to another sequence
    long copies_on_write[2] = {0, 0};
    int pages_shared[2] = {0, 0};                              // distinct pages referenced by two or more sequences
    long refs[2] = {0, 0};                                     // references of all sequences; refs - pages_referenced = pages saved by sharing
    KvTierStats tier[2];                                       // host transfers of each pool
    // HOUSHO_MUSE_KV_CHECK only (read from the device page tables before every step, see k_table_check): steps
    // checked; the most pages one row read in one layer of a pool; the most pages a row's sequence held in a pool
    long check_steps = 0, read_pages_max[2] = {0, 0}, held_pages_max[2] = {0, 0};
    size_t gpu_bytes_in_use() const { return (size_t) (pages_total[0] - pages_free[0] - pages_pending[0]) * page_bytes[0] + (size_t) (pages_total[1] - pages_free[1] - pages_pending[1]) * page_bytes[1]; }
    size_t bytes_referenced() const { return (size_t) pages_referenced[0] * page_bytes[0] + (size_t) pages_referenced[1] * page_bytes[1]; }
};

class MuseGpu final : public GpuModel {
  public:
    // Loads every matrix to the GPU as stored (the token embedding stays in the mapped file: rows are uploaded per
    // step). Throws std::runtime_error.
    MuseGpu(const Gguf & g, const EngineOptions & o);
    ~MuseGpu() override;
    MuseGpu(const MuseGpu &) = delete;
    MuseGpu & operator=(const MuseGpu &) = delete;

    const MuseConfig & config() const { return c_; }
    int n_vocab() const override { return c_.n_vocab; }
    int position(int slot) const override { return pos_[(size_t) slot]; }

    // no recurrent state: neutral semantics (gpu_model.h)
    bool has_state() const override { return false; }
    bool resident(int) const override { return false; }
    bool on_host(int) const override { return false; }
    int state_buffers_free() const override { return n_slots_; }
    size_t state_bytes() const override { return 0; }
    const StateStats & state_stats() const override { return sstats_; }
    void evict_state(int) override {}

    void decode(const std::vector<int32_t> & tokens, const std::vector<int> & slots, const std::vector<char> & want, std::vector<int32_t> * argmax,
                std::vector<float> * logits = nullptr) override;
    void fork(int src, int dst) override;
    void release(int slot) override;
    void synchronize() override;
    void evict(int slot) override;
    void prefetch(int slot) override;
    bool prefetch_if_free(int slot) override;
    SlotTierStats slot_tier(int slot) const override;
    void kv_privatize(int slot) override;
    void kv_check() const override;
    const KvTierStats & kv_tier() const override;
    bool kv_step_fits(const std::vector<int> & slots, const std::vector<int> & new_positions) const override;
    bool kv_tiered() const override;
    size_t kv_host_bytes() const override;
    size_t kv_page_bytes() const override;
    int kv_pages_free() const override;
    void read_logits(int row, float * dst) override;
    const int32_t * candidates(int row, int k) override;
    VramReport vram() const override;
    GpuIoStats io_stats() const override { return io_; }

    // Tests: the residual after every layer of the last token of each following decode ([layer][n_embd]; one
    // synchronous readback per layer). nullptr: off.
    void set_trace(std::vector<std::vector<float>> * hidden) { trace_ = hidden; }
    // Diagnosis (cuda/muse_layer.h, MuseDiag): counters and dumps of the following decodes. nullptr: off.
    void set_diag(MuseDiag * diag) { diag_ = diag; }
    // Diagnosis: true when the object was made with HOUSHO_MUSE_KV_F32=1 in the environment. The page pool then
    // holds float32 K/V rows (twice the bytes per position) and attention reads them without a float16 cast.
    // Not a production mode: it exists to separate the effect of the float16 K/V rows from everything else.
    bool kv_f32() const { return kv_f32_; }
    const KvManager & kv() const { return *kv_; }             // the global pool (ring off: the only pool)
    const KvManager * kv_local() const { return kvl_; }        // the window pool of the sliding layers; null with the ring off
    bool kv_ring() const { return kvl_ != nullptr; }
    MuseKvUsage kv_usage() const;
    // Bytes of the pages the slot references (a page shared with other slots counts in full), and its page counts.
    size_t kv_slot_bytes(int slot) const override;
    std::string kv_pools_json() const override;
    std::string step_stats_json() const override;   // HOUSHO_MUSE_STEP_STATS: a JSON array, refreshed every 256 steps ("" when off)
    int kv_slot_pages(int slot, int pool) const;
    // Tests only (no host tier): a sequence's positional rows to a file and back into an empty slot of a model made
    // with the same options and ring setting (KvManager::save_slot). Lets a long evaluation continue in another process.
    void kv_save(int slot, const std::string & path) const;
    void kv_load(int slot, const std::string & path);
    int kv_idx_width() const { return idx_width_; }     // 0, or 1 when the runtime refused zero-size buffers (see the constructor)
    double load_seconds = 0;

  private:
    const Gguf & g_;
    MuseConfig c_;
    int n_slots_ = 0, max_tokens_ = 0, max_outputs_ = 0, n_layers_ = 0, idx_width_ = 0;
    std::vector<int> pos_;
    StateStats sstats_;     // stays zero
    GpuIoStats io_;
    std::vector<MuseLayerW> layers_;
    MuseHeadW head_;
    MuseWs ws_;
    KvManager * kv_ = nullptr;          // all planes, or (ring) the planes of the full layers
    KvManager * kvl_ = nullptr;         // ring: the planes of the sliding layers, a window pool
    void * xfer_ = nullptr, * xfer_l_ = nullptr;    // transfer streams of the host tier, one per pool
    std::vector<int> plane_;            // per layer: its plane in its pool
    // HOUSHO_MUSE_KV_LO=<layers> (default off; "all", "0-39", "0-15+20-39"): the K / V rows of these layers are kept
    // as two float16 terms (hi + lo, about 22 significand bits) in two planes of the layer's pool, and their attention
    // is the Tensor-Core kernel with both terms. The pools, page tables, forks, trims, eviction and the ring work on
    // pages and are unchanged; a page has more planes (GpuModelTraits::kv_bytes_per_position counts them).
    std::vector<int> plane_lo_;         // per layer: the plane of its low terms (-1: none)
    int n_lo_local_ = 0, n_lo_global_ = 0;
    bool lo8_in_ring_ = false;          // HOUSHO_MUSE_KV_LO8_RECENT: the residual planes of the global layers are in kvl_
    std::vector<char> kv_i16_;          // per layer: 1 = HOUSHO_MUSE_KV_I16 (int16 rows + scales in the index plane); 2, 3 = HOUSHO_MUSE_KV_LO8 (int8 residuals in the K / V half of plane_lo_)
    bool kv_debug_ = false;             // HOUSHO_MUSE_KV_CHECK
    long chk_steps_ = 0, chk_read_[2] = {0, 0}, chk_held_[2] = {0, 0};
    // HOUSHO_MUSE_STEP_STATS=1: host time of the launches and of the wait for the GPU per step, by kind of step, row
    // count and position; with HOUSHO_MUSE_PROFILE=1 also the component times. =2 (probe, measurement only): every step
    // is captured as a CUDA graph, its nodes are counted, and the graph is instantiated and launched once in place of
    // the direct launches. Printed when the model is destroyed (stderr, lines "MUSE_STEP_STATS {json}").
    struct StepAcc {
        long steps = 0, rows = 0, prompt_rows = 0, decode_rows = 0;
        double pos_sum = 0, enq_s = 0, prep_s = 0, wait_s = 0, prof_ms[32] = {};
        long g_kernels = 0, g_memcpys = 0, g_memsets = 0, g_other = 0;
        double g_capture_s = 0, g_inst_s = 0, g_launch_s = 0, g_exec_s = 0;
    };
    int step_stats_ = 0;
    std::map<int, StepAcc> step_acc_;
    void step_stats_print() const;
    std::string step_stats_build() const;
    mutable std::mutex ss_mu_;
    std::string ss_json_;
    long ss_tick_ = 0;
    bool local_covers_all_ = false;     // ring: the local pool holds the window of every slot + a step's headroom
    mutable KvTierStats tier_sum_;      // both pools together (kv_tier())
    size_t embd_row_ = 0;               // bytes of a token embedding row as stored
    uint8_t * h_embd_ = nullptr;        // pinned staging [max_tokens][embd_row_]
    uint8_t * d_embd_raw_ = nullptr;
    float * d_x_ = nullptr;             // residual [max_tokens][n_embd]
    float * d_xout_ = nullptr, * d_y_ = nullptr;    // [max_outputs][n_embd]
    float * d_logits_ = nullptr;        // [max_outputs][n_vocab]
    int * d_slots_ = nullptr, * d_pos_ = nullptr, * d_want_ = nullptr, * d_argmax_ = nullptr, * d_cand_ = nullptr;
    size_t io_bytes_ = 0;
    int last_n_out_ = 0;
    bool cand_ready_ = false;
    std::vector<int32_t> cand_host_;
    std::vector<std::vector<float>> * trace_ = nullptr;
    MuseDiag * diag_ = nullptr;
    bool kv_f32_ = false;
};

} // namespace housho::native::cuda
