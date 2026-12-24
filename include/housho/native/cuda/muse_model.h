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
// Positional memory, this version: ONE KvManager pool; a row is the float16 K and V of all 52 layers of a position
// (52 x 2 heads x 128 x 2 (K, V) x 2 B = 53,248 B per position, 3.25 MiB per page of 64 positions), kept for every
// position of the sequence. The window of the 39 sliding layers is applied as a mask in the attention kernel
// (attend iff 0 <= p - s < 2,048); the 13 full layers read every position.
// Later memory optimisation (not in this version): the sliding layers need their rows only for the last 2,048
// positions. Of the 53,248 B per position, 39 x 1,024 = 39,936 B belong to sliding layers and 13 x 1,024 = 13,312 B to
// full layers; with two pools (or a trim of the sliding planes) a sequence of n > 2,048 positions would hold
// 13,312 n + 39,936 x 2,048 B instead of 53,248 n B (at n = 131,072: 1.83 GiB instead of 6.5 GiB).
// Fork, copy on write, the host and disk tiers and eviction are KvManager's, unchanged: a page is the unit, whatever
// its planes hold.
//
// The attention kernel streams over the positions (cuda/muse_layer.h): no buffer of the step grows with the context
// length, so a 1-row step over a long context and a 1,024-row prompt chunk use the same fixed workspace.
#pragma once

#include "housho/native/cuda/gpu_model.h"
#include "housho/native/cuda/muse_layer.h"
#include "housho/native/muse.h"

namespace housho::native::cuda {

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
    const KvManager & kv() const { return *kv_; }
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
    KvManager * kv_ = nullptr;
    void * xfer_ = nullptr;             // transfer stream of the host tier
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
