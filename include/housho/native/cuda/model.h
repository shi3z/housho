// Qwen3.8 Flash Next on the GPU: the whole decode step for a batch of sequences.
// Model-specific static execution path: the layers are launched in order from host code,
// no graph is built or interpreted. All tensors of a step stay on the GPU; the host
// supplies per token the embedding row and the per-layer-embedding rows (gathered from the
// mapped file) and receives the chosen token (and the logits only when asked).
//
// A sequence lives in a slot: recurrent state by value per slot, positional rows through
// the slot's page table (shared after a fork, copied on write).
#pragma once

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

class QwenGpu {
  public:
    // n_layers < 0: all layers. kv_pages: physical pages of 64 positions in the pool.
    QwenGpu(const Gguf & g, int max_tokens, int n_slots, int max_positions, int kv_pages, int n_layers = -1);
    ~QwenGpu();
    QwenGpu(const QwenGpu &) = delete;
    QwenGpu & operator=(const QwenGpu &) = delete;

    const QwenConfig & config() const { return c_; }
    int position(int slot) const { return pos_[slot]; }

    // One token for each of the given (distinct) slots. argmax: greedy choice per token.
    // logits: when not null, receives [T][vocab] (a large readback, for tests).
    void step(const std::vector<int32_t> & tokens, const std::vector<int> & slots, std::vector<int32_t> * argmax, std::vector<float> * logits = nullptr);
    // dst must be empty. Complete before any later step can run (same stream).
    void fork(int src, int dst);
    void release(int slot);
    void synchronize();

    VramReport vram() const;
    const KvManager & kv() const { return *kv_; }
    double load_seconds = 0;

  private:
    const Gguf & g_;
    QwenConfig c_;
    int max_tokens_, n_slots_, n_layers_;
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
    int *d_slots_ = nullptr, *d_pos_ = nullptr, *d_argmax_ = nullptr;
    size_t io_bytes_ = 0;
};

} // namespace housho::native::cuda
