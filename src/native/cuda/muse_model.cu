#include "housho/native/cuda/muse_model.h"

#include <stdexcept>

namespace housho::native::cuda {

namespace {
[[noreturn]] void todo(const char * what) { throw std::runtime_error(std::string("muse-glimmer: ") + what + " is not implemented yet"); }
} // namespace

MuseGpu::MuseGpu(const Gguf & g, const EngineOptions & o) : g_(g), c_(MuseConfig::from(g)), n_slots_(o.n_slots), pos_((size_t) o.n_slots, 0) {
    c_.validate(g_);
    todo("the GPU forward pass (configuration and tensors of the file are valid)");
}
MuseGpu::~MuseGpu() = default;

void MuseGpu::decode(const std::vector<int32_t> &, const std::vector<int> &, const std::vector<char> &, std::vector<int32_t> *, std::vector<float> *) { todo("decode"); }
void MuseGpu::fork(int, int) { todo("fork"); }
void MuseGpu::release(int) { todo("release"); }
void MuseGpu::synchronize() { todo("synchronize"); }
void MuseGpu::evict(int) { todo("evict"); }
void MuseGpu::prefetch(int) { todo("prefetch"); }
bool MuseGpu::prefetch_if_free(int) { todo("prefetch_if_free"); }
SlotTierStats MuseGpu::slot_tier(int) const { todo("slot_tier"); }
void MuseGpu::kv_privatize(int) { todo("kv_privatize"); }
void MuseGpu::kv_check() const { todo("kv_check"); }
const KvTierStats & MuseGpu::kv_tier() const { return tier_; }
bool MuseGpu::kv_step_fits(const std::vector<int> &, const std::vector<int> &) const { todo("kv_step_fits"); }
bool MuseGpu::kv_tiered() const { todo("kv_tiered"); }
size_t MuseGpu::kv_host_bytes() const { todo("kv_host_bytes"); }
size_t MuseGpu::kv_page_bytes() const { todo("kv_page_bytes"); }
int MuseGpu::kv_pages_free() const { todo("kv_pages_free"); }
void MuseGpu::read_logits(int, float *) { todo("read_logits"); }
const int32_t * MuseGpu::candidates(int, int) { todo("candidates"); }
VramReport MuseGpu::vram() const { todo("vram"); }

} // namespace housho::native::cuda
