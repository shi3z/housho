// Muse Glimmer on the GPU: load, step driver, sequences (see cuda/muse_model.h).
#include "housho/native/cuda/muse_model.h"
#include "housho/native/cuda/muse_attn.h"
#include "housho/native/cuda/step_kernels.h"
#include "housho/native/cuda/stream.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace housho::native::cuda {

namespace {

void ck(cudaError_t e, const char * what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
template <class T> T * dalloc(size_t n, size_t & total) {
    void * p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T)), "cudaMalloc");
    total += n * sizeof(T);
    return (T *) p;
}
double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// KvManager with an indexer width of 0 allocates, copies and fills buffers of 0 bytes at a null address. Whether the
// runtime accepts every such call is checked here once instead of assumed.
bool zero_size_calls_ok() {
    void * p = nullptr;
    char host = 0;
    bool ok = cudaMalloc(&p, 0) == cudaSuccess;
    ok = ok && cudaMemset(p, 0xff, 0) == cudaSuccess;
    ok = ok && cudaMemsetAsync(p, 0xff, 0, 0) == cudaSuccess;
    ok = ok && cudaMemcpyAsync(p, p, 0, cudaMemcpyDeviceToDevice, hs()) == cudaSuccess;
    ok = ok && cudaMemcpyAsync(&host, p, 0, cudaMemcpyDeviceToHost, hs()) == cudaSuccess;
    ok = ok && cudaMemcpyAsync(p, &host, 0, cudaMemcpyHostToDevice, hs()) == cudaSuccess;
    if (p) cudaFree(p);
    cudaGetLastError();     // a refused call must not be reported by a later check
    return ok;
}

} // namespace

MuseGpu::MuseGpu(const Gguf & g, const EngineOptions & o) : g_(g), c_(MuseConfig::from(g)), n_slots_(o.n_slots), max_tokens_(o.max_tokens), pos_((size_t) o.n_slots, 0) {
    const double t0 = now();
    c_.validate(g_);
    if (n_slots_ < 1 || max_tokens_ < 1) throw std::runtime_error("muse-glimmer: no slot or no token per step");
    n_layers_ = o.n_layers < 0 ? c_.n_layer : std::min(o.n_layers, c_.n_layer);
    max_outputs_ = o.max_outputs > 0 ? std::min(o.max_outputs, max_tokens_) : max_tokens_;
    ws_ = muse_workspace(c_, max_tokens_);          // checks the head geometry before anything large is uploaded
    for (int l = 0; l < n_layers_; ++l) {
        layers_.push_back(muse_layer_upload(g_, c_, l));
        if (getenv("HOUSHO_LOAD_VERBOSE")) fprintf(stderr, "layer %d on the GPU (%.0f s)\n", l, now() - t0);
    }
    head_ = muse_head_upload(g_, c_);

    // Positional pages: every layer is a plane of the page (also layers beyond n_layers, so that the page size does
    // not depend on a test option); K and V planes only.
    idx_width_ = zero_size_calls_ok() ? 0 : 1;
    if (idx_width_) fprintf(stderr, "muse-glimmer: the CUDA runtime refuses zero-size buffers; the page pool carries 2 unused bytes per layer and position\n");
    if (o.kv_host_pages > 0) {
        cudaStream_t xs;
        ck(cudaStreamCreateWithFlags(&xs, cudaStreamNonBlocking), "stream");
        xfer_ = xs;
    }
    // Diagnosis only (default off): float32 K/V rows, as a pool of rows twice as wide (see muse_layer_forward).
    kv_f32_ = getenv("HOUSHO_MUSE_KV_F32") && atoi(getenv("HOUSHO_MUSE_KV_F32"));
    if (kv_f32_) fprintf(stderr, "muse-glimmer: HOUSHO_MUSE_KV_F32=1: float32 K/V rows (DIAGNOSIS ONLY, twice the page size, reference attention kernel)\n");
    kv_ = new KvManager(c_.n_layer, c_.kv_dim() * (kv_f32_ ? 2 : 1), idx_width_, o.kv_pages, n_slots_, o.max_positions, 64, o.kv_host_pages, xfer_);
    if (o.kv_poison || (getenv("HOUSHO_KV_POISON") && atoi(getenv("HOUSHO_KV_POISON")))) kv_->set_poison(true);
    if (o.kv_disk_pages > 0 && o.kv_host_pages > 0) kv_->enable_disk(o.kv_disk_path.c_str(), o.kv_disk_pages);

    const size_t T = (size_t) max_tokens_;
    const GTensor & te = g_.get("token_embd.weight");
    embd_row_ = (size_t) c_.n_embd / 256 * 144;
    if (te.type != GType::Q4_K || te.nbytes != (size_t) c_.n_vocab * embd_row_) throw std::runtime_error("muse-glimmer: token embedding is expected as Q4_K rows");
    void * p = nullptr;
    ck(cudaHostAlloc(&p, T * embd_row_, cudaHostAllocDefault), "pinned"), h_embd_ = (uint8_t *) p;
    d_embd_raw_ = dalloc<uint8_t>(T * embd_row_, io_bytes_);
    d_x_ = dalloc<float>(T * c_.n_embd, io_bytes_);
    d_xout_ = dalloc<float>((size_t) max_outputs_ * c_.n_embd, io_bytes_);
    d_y_ = dalloc<float>((size_t) max_outputs_ * c_.n_embd, io_bytes_);
    d_logits_ = dalloc<float>((size_t) max_outputs_ * c_.n_vocab, io_bytes_);
    d_slots_ = dalloc<int>(T, io_bytes_);
    d_pos_ = dalloc<int>(T, io_bytes_);
    d_want_ = dalloc<int>(T, io_bytes_);
    d_argmax_ = dalloc<int>(T, io_bytes_);
    d_cand_ = dalloc<int>((size_t) max_outputs_ * (1 + 2 * kCandCap), io_bytes_);
    load_seconds = now() - t0;
}

MuseGpu::~MuseGpu() {
    cudaDeviceSynchronize();
    delete kv_;
    if (h_embd_) cudaFreeHost(h_embd_);
    for (auto & L : layers_) {
        for (Q4KMat * m : {&L.q, &L.k, &L.v, &L.gate, &L.o, &L.ffn_gate, &L.ffn_up, &L.ffn_down}) q4k_free(*m);
        for (float * f : {L.attn_norm, L.post_attn_norm, L.ffn_norm, L.post_ffw_norm, L.q_norm, L.k_norm}) cudaFree(f);
    }
    q4k_free(head_.out);
    cudaFree(head_.out_norm);
    for (void * f : {(void *) ws_.h, (void *) ws_.q, (void *) ws_.k, (void *) ws_.v, (void *) ws_.gate, (void *) ws_.att, (void *) ws_.br, (void *) ws_.fg, (void *) ws_.fu,
                     (void *) ws_.inv_freq, ws_.tc_d.xh, (void *) ws_.tc_d.s0, ws_.tc_q.xh, (void *) ws_.tc_q.s0, ws_.tc_ff.xh, (void *) ws_.tc_ff.s0, (void *) d_embd_raw_, (void *) d_x_, (void *) d_xout_, (void *) d_y_, (void *) d_logits_, (void *) d_slots_, (void *) d_pos_,
                     (void *) d_want_, (void *) d_argmax_, (void *) d_cand_})
        cudaFree(f);
    if (xfer_) cudaStreamDestroy((cudaStream_t) xfer_);
}

void MuseGpu::synchronize() { ck(cudaDeviceSynchronize(), "synchronize"); }

void MuseGpu::decode(const std::vector<int32_t> & tokens, const std::vector<int> & slots, const std::vector<char> & want, std::vector<int32_t> * argmax,
                     std::vector<float> * logits) {
    const int T = (int) tokens.size(), d = c_.n_embd;
    if (T == 0) return;
    const auto t_begin = std::chrono::steady_clock::now();
    auto since = [](std::chrono::steady_clock::time_point t) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count(); };
    if (T > max_tokens_ || slots.size() != tokens.size() || (!want.empty() && want.size() != tokens.size())) throw std::runtime_error("decode: bad batch");
    // runs of consecutive tokens of one slot; a slot has one run per step
    std::vector<int> run_len, run_slot, pos((size_t) T), out_rows;
    {
        std::vector<char> seen((size_t) n_slots_, 0);
        for (int i = 0; i < T; ++i) {
            if (slots[(size_t) i] < 0 || slots[(size_t) i] >= n_slots_) throw std::runtime_error("decode: slot out of range");
            if (tokens[(size_t) i] < 0 || tokens[(size_t) i] >= c_.n_vocab) throw std::runtime_error("decode: token id out of range");
            if (i == 0 || slots[(size_t) i] != slots[(size_t) i - 1]) {
                if (seen[(size_t) slots[(size_t) i]]) throw std::runtime_error("decode: the tokens of a slot must be consecutive");
                seen[(size_t) slots[(size_t) i]] = 1;
                run_len.push_back(0), run_slot.push_back(slots[(size_t) i]);
            }
            pos[(size_t) i] = pos_[(size_t) slots[(size_t) i]] + run_len.back()++;
            if (want.empty() || want[(size_t) i]) out_rows.push_back(i);
        }
    }
    const int R = (int) run_slot.size(), n_out = (int) out_rows.size();
    if (n_out > max_outputs_) throw std::runtime_error("decode: more outputs than max_outputs");
    // Positional pages: the step is refused here, before anything is changed, if its sequences and their new
    // positions cannot be on the GPU together. Past this point no allocation of the step can fail.
    if (!kv_->step_fits(run_slot, run_len)) throw std::runtime_error("kv pool: the step does not fit (its sequences and new positions need more pages than the pool can free)");
    // embedding rows as stored, from the mapped file
    const GTensor & te = g_.get("token_embd.weight");
    for (int i = 0; i < T; ++i) memcpy(h_embd_ + (size_t) i * embd_row_, te.data + (size_t) tokens[(size_t) i] * embd_row_, embd_row_);
    io_.host_prep_s += since(t_begin);
    io_.h2d_input_bytes += (size_t) T * (embd_row_ + 8) + (n_out > 0 && n_out != T ? (size_t) n_out * 4 : 0);
    kv_->begin_step(run_slot);                                  // none of the step's sequences can be a victim from here on
    for (int i = 0; i < R; ++i) kv_->use(run_slot[(size_t) i]); // their pages: on the GPU, transfers awaited
    for (int i = 0; i < T; ++i) kv_->append(slots[(size_t) i]); // the rows of the new positions are writable; page tables are current
    // The pinned staging buffer is not reused before the readback at the end of the step.
    muse_prof_mark(-1);
    ck(cudaMemcpyAsync(d_embd_raw_, h_embd_, (size_t) T * embd_row_, cudaMemcpyHostToDevice, hs()), "upload");
    ck(cudaMemcpyAsync(d_slots_, slots.data(), (size_t) T * 4, cudaMemcpyHostToDevice, hs()), "upload");
    ck(cudaMemcpyAsync(d_pos_, pos.data(), (size_t) T * 4, cudaMemcpyHostToDevice, hs()), "upload");
    if (n_out > 0 && n_out != T) ck(cudaMemcpyAsync(d_want_, out_rows.data(), (size_t) n_out * 4, cudaMemcpyHostToDevice, hs()), "upload");
    muse_attn_step(*std::max_element(pos.begin(), pos.end()));      // lets the fast attention size its use of the score workspace
    q4k_decode_rows(d_embd_raw_, T, d, ws_.h);
    muse_embed_norm(c_, ws_.h, T, d_x_);
    muse_prof_mark(kProfEmbed);
    if (trace_) trace_->assign(layers_.size(), {});
    ws_.h_ready = false;
    for (size_t l = 0; l < layers_.size(); ++l) {
        muse_layer_forward(layers_[l], c_, ws_, kv_->dev(), d_slots_, d_pos_, d_x_, T, l + 1 < layers_.size() ? &layers_[l + 1] : nullptr, diag_);
        if (trace_) {
            (*trace_)[l].resize((size_t) d);
            ck(cudaMemcpy((*trace_)[l].data(), d_x_ + (size_t) (T - 1) * d, (size_t) d * 4, cudaMemcpyDeviceToHost), "trace");
        }
    }
    if (n_out > 0) {
        const float * res = d_x_;
        if (n_out != T) {
            launch_take_rows(d_x_, d_want_, n_out, d, d_xout_);
            res = d_xout_;
        }
        muse_head_forward(head_, c_, ws_, res, n_out, d_y_, d_logits_);
        muse_prof_mark(kProfHead);
        launch_argmax(d_logits_, n_out, c_.n_vocab, d_argmax_);
        muse_prof_mark(kProfArgmax);
    }
    last_n_out_ = n_out;
    cand_ready_ = false;
    ck(cudaGetLastError(), "step");
    io_.enqueue_s += since(t_begin);
    const auto t_read = std::chrono::steady_clock::now();
    // the only readback of a step (synchronizes)
    if (argmax && n_out > 0) {
        argmax->resize((size_t) n_out);
        ck(cudaMemcpy(argmax->data(), d_argmax_, (size_t) n_out * 4, cudaMemcpyDeviceToHost), "argmax");
        ++io_.argmax_readbacks, io_.argmax_readback_bytes += (size_t) n_out * 4;
    } else {
        if (argmax) argmax->clear();
        ck(cudaStreamSynchronize(hs()), "synchronize");
    }
    io_.readback_s += since(t_read);
    muse_prof_step_end();
    if (logits) {
        logits->resize((size_t) n_out * c_.n_vocab);
        if (n_out) ck(cudaMemcpy(logits->data(), d_logits_, logits->size() * 4, cudaMemcpyDeviceToHost), "logits");
    }
    for (int i = 0; i < T; ++i) ++pos_[(size_t) slots[(size_t) i]];
}

void MuseGpu::fork(int src, int dst) {
    if (pos_[(size_t) dst] != 0) throw std::logic_error("fork: destination slot is in use");
    kv_->fork(src, dst);        // page table only; a shared last page is copied by the side that appends to it first
    pos_[(size_t) dst] = pos_[(size_t) src];
}

void MuseGpu::release(int slot) {
    kv_->release(slot);
    pos_[(size_t) slot] = 0;
}

void MuseGpu::evict(int slot) { kv_->evict(slot); }                 // a no-op without the host tier
void MuseGpu::prefetch(int slot) { kv_->restore(slot, false); }     // only into free pages; all or nothing
bool MuseGpu::prefetch_if_free(int slot) { return kv_->restore_if_free(slot); }
void MuseGpu::kv_privatize(int slot) { kv_->privatize(slot); }
void MuseGpu::kv_check() const { kv_->check(); }
int MuseGpu::kv_pages_free() const { return kv_->pages_total() - kv_->pages_in_use() + kv_->pages_reclaimable(); }
bool MuseGpu::kv_step_fits(const std::vector<int> & slots, const std::vector<int> & new_positions) const { return kv_->step_fits(slots, new_positions); }
bool MuseGpu::kv_tiered() const { return kv_->tiered(); }
const KvTierStats & MuseGpu::kv_tier() const { return kv_->tier_stats(); }
size_t MuseGpu::kv_host_bytes() const { return kv_->host_bytes(); }
size_t MuseGpu::kv_page_bytes() const { return kv_->page_bytes(); }

SlotTierStats MuseGpu::slot_tier(int slot) const {
    SlotTierStats t;
    const KvSlotStats & k = kv_->slot_stats(slot);
    t.kv_evictions = k.evictions, t.kv_restores = k.restores, t.kv_pages_to_host = k.pages_to_host, t.kv_pages_to_gpu = k.pages_to_gpu;
    return t;
}

const int32_t * MuseGpu::candidates(int row, int k) {
    if (row < 0 || row >= last_n_out_ || k > kCandK) return nullptr;
    if (!cand_ready_) {
        const auto t_c = std::chrono::steady_clock::now();
        launch_candidates(d_logits_, last_n_out_, c_.n_vocab, d_argmax_, kCandK, kCandCap, d_cand_);
        cand_host_.resize((size_t) last_n_out_ * (1 + 2 * kCandCap));
        ck(cudaMemcpy(cand_host_.data(), d_cand_, cand_host_.size() * 4, cudaMemcpyDeviceToHost), "candidates");
        cand_ready_ = true;
        ++io_.cand_readbacks, io_.cand_readback_bytes += cand_host_.size() * 4;
        io_.cand_readback_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t_c).count();
    }
    const int32_t * r = cand_host_.data() + (size_t) row * (1 + 2 * kCandCap);
    return r[0] < 0 ? nullptr : r;
}

void MuseGpu::read_logits(int row, float * dst) {
    if (row < 0 || row >= max_outputs_) throw std::out_of_range("read_logits: row");
    ck(cudaMemcpy(dst, d_logits_ + (size_t) row * c_.n_vocab, (size_t) c_.n_vocab * 4, cudaMemcpyDeviceToHost), "logits");
}

VramReport MuseGpu::vram() const {
    VramReport r;
    size_t attn = 0, ffn = 0, other = 0;
    for (const auto & L : layers_) {
        const size_t a = L.q.bytes + L.k.bytes + L.v.bytes + L.gate.bytes + L.o.bytes, f = L.ffn_gate.bytes + L.ffn_up.bytes + L.ffn_down.bytes;
        attn += a, ffn += f, other += L.bytes - a - f;
    }
    r.bytes["weights: attention matrices (Q4_K)"] = attn;
    r.bytes["weights: feed-forward matrices (Q4_K)"] = ffn;
    r.bytes["weights: norm gains (float32)"] = other + (head_.bytes - head_.out.bytes);
    r.bytes["weights: output projection (Q4_K)"] = head_.out.bytes;
    r.bytes[kv_f32_ ? "positional pages (K, V float32: DIAGNOSIS) + tables" : "positional pages (K, V float16) + tables"] = kv_->bytes();
    r.bytes["compute workspace"] = ws_.bytes + io_bytes_;
    return r;
}

} // namespace housho::native::cuda
