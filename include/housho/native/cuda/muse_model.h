// Muse Glimmer 1.5 on the GPU. SKELETON: the configuration is parsed and every tensor is checked against it; the
// forward pass does not exist yet and the constructor says so.
//
// A sequence of this model is positional rows only (K and V of every layer through the slot's page tables). There is
// no recurrent state: nothing of QwenGpu's state arena, state buffers, seats or private state copies belongs here,
// and none of it must be reused with a state size of 0 (a zero-byte state would be "evicted" into a zero-byte host
// block and counted as present). The state methods of GpuModel have the neutral meaning documented in gpu_model.h and
// are final here.
#pragma once

#include "housho/native/cuda/gpu_model.h"
#include "housho/native/muse.h"

namespace housho::native::cuda {

class MuseGpu final : public GpuModel {
  public:
    // Parses MuseConfig, validates the tensors, then throws std::runtime_error("... not implemented yet").
    MuseGpu(const Gguf & g, const EngineOptions & o);
    ~MuseGpu() override;
    MuseGpu(const MuseGpu &) = delete;
    MuseGpu & operator=(const MuseGpu &) = delete;

    const MuseConfig & config() const { return c_; }
    int n_vocab() const override { return c_.n_vocab; }
    int position(int slot) const override { return pos_[slot]; }

    // no recurrent state: neutral semantics (gpu_model.h)
    bool has_state() const override { return false; }
    bool resident(int) const override { return false; }
    bool on_host(int) const override { return false; }
    int state_buffers_free() const override { return n_slots_; }
    size_t state_bytes() const override { return 0; }
    const StateStats & state_stats() const override { return sstats_; }
    void evict_state(int) override {}

    // to be implemented with the forward pass (all throw for now)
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

  private:
    const Gguf & g_;
    MuseConfig c_;
    int n_slots_ = 0;
    std::vector<int> pos_;
    StateStats sstats_;     // stays zero
    KvTierStats tier_;
};

} // namespace housho::native::cuda
