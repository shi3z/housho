#include "housho/native/cuda/model.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>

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

// residual = hc copies of the token embedding
__global__ void k_embed(const float * emb, int hc, int d, float * res) {
    const int t = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d) return;
    const float v = emb[(size_t) t * d + i];
    for (int s = 0; s < hc; ++s) res[((size_t) t * hc + s) * d + i] = v;
}

// first maximum of each token's logits
__global__ void k_argmax(const float * logits, int n, int * out) {
    __shared__ float bv[1024];
    __shared__ int bi[1024];
    const float * x = logits + (size_t) blockIdx.x * n;
    float v = -INFINITY;
    int at = 0x7fffffff;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        if (x[i] > v) v = x[i], at = i;
    bv[threadIdx.x] = v, bi[threadIdx.x] = at;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if ((int) threadIdx.x < s) {
            const float ov = bv[threadIdx.x + s];
            const int oi = bi[threadIdx.x + s];
            if (ov > bv[threadIdx.x] || (ov == bv[threadIdx.x] && oi < bi[threadIdx.x])) bv[threadIdx.x] = ov, bi[threadIdx.x] = oi;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) out[blockIdx.x] = bi[0];
}

} // namespace

// defined in layer.cu
void head_forward(const MixerW & m, const QwenConfig & c, LayerWs & s, const float * d_res, int T);
MixerW head_upload(const Gguf & g, size_t & bytes);

size_t VramReport::total() const {
    size_t t = 0;
    for (auto & kv : bytes) t += kv.second;
    return t;
}
std::string VramReport::table() const {
    std::string o;
    char buf[160];
    for (auto & kv : bytes) {
        snprintf(buf, sizeof(buf), "  %-44s %8.3f GiB\n", kv.first.c_str(), kv.second / 1073741824.0);
        o += buf;
    }
    snprintf(buf, sizeof(buf), "  %-44s %8.3f GiB\n", "total allocated by the engine", total() / 1073741824.0);
    return o + buf;
}

QwenGpu::QwenGpu(const Gguf & g, int max_tokens, int n_slots, int max_positions, int kv_pages, int n_layers)
    : g_(g), c_(QwenConfig::from(g)), max_tokens_(max_tokens), n_slots_(n_slots) {
    const double t0 = now();
    n_layers_ = n_layers < 0 ? c_.n_layer : std::min(n_layers, c_.n_layer);
    layers_.resize(n_layers_);
    int n_attn = 0;
    for (int i = 0; i < c_.n_layer; ++i) n_attn += !c_.is_recurrent[i];
    for (int il = 0; il < n_layers_; ++il) {
        Layer & L = layers_[il];
        L.rec = c_.is_recurrent[il], L.ple = c_.is_ple[il];
        if (L.rec) {
            L.rw = rec_upload(g, c_, il);
            L.st = rec_state(L.rw, n_slots);
        } else {
            L.aw = attn_upload(g, c_, il);
        }
        if (L.ple) {
            L.pw = ple_upload(g, c_, il);
            L.pst = ple_state(c_, L.pw, n_slots);
        }
        if (getenv("HOUSHO_LOAD_VERBOSE")) fprintf(stderr, "layer %d on the GPU (%.0f s)\n", il, now() - t0);
    }
    size_t hb = 0;
    head_ = head_upload(g, hb);
    out_ = q6_upload(g.get("output.weight"));
    const MoeWeights & moe = layers_[0].rec ? layers_[0].rw.moe : layers_[0].aw.moe;
    ws_ = layer_workspace(c_, moe, max_tokens);
    for (auto & L : layers_)
        if (!L.rec) {
            aws_ = attn_workspace(L.aw, max_tokens, max_positions);
            break;
        }
    kv_ = new KvManager(n_attn, c_.head_dim * c_.n_head_kv, c_.idx_dim, kv_pages, n_slots, max_positions);
    pos_.assign(n_slots, 0);
    window_.resize(n_slots);
    const size_t T = max_tokens;
    d_emb_ = dalloc<float>(T * c_.n_embd, io_bytes_);
    d_ple_ = dalloc<float>(T * c_.n_embd, io_bytes_);
    d_res_ = dalloc<float>(T * c_.hc_dim(), io_bytes_);
    d_logits_ = dalloc<float>(T * c_.n_vocab, io_bytes_);
    d_slots_ = dalloc<int>(T, io_bytes_);
    d_pos_ = dalloc<int>(T, io_bytes_);
    d_argmax_ = dalloc<int>(T, io_bytes_);
    io_bytes_ += hb;
    load_seconds = now() - t0;
}

QwenGpu::~QwenGpu() { delete kv_; }

void QwenGpu::synchronize() { ck(cudaDeviceSynchronize(), "synchronize"); }

void QwenGpu::step(const std::vector<int32_t> & tokens, const std::vector<int> & slots, std::vector<int32_t> * argmax, std::vector<float> * logits) {
    const int T = (int) tokens.size(), d = c_.n_embd;
    if (T == 0) return;
    if (T > max_tokens_ || slots.size() != tokens.size()) throw std::runtime_error("step: bad batch");
    // host side: embedding rows from the mapped file, page tables, positions
    const GTensor & te = g_.get("token_embd.weight");
    std::vector<float> emb((size_t) T * d), ple;
    std::vector<int> pos(T);
    bool any_ple = false;
    for (auto & L : layers_) any_ple |= L.ple;
    if (any_ple) ple.resize((size_t) T * d);
    int max_pos = 0;
#pragma omp parallel for
    for (int i = 0; i < T; ++i) {
        dequantize(te, (uint64_t) tokens[i] * d, d, &emb[(size_t) i * d]);
        const auto & win = window_[slots[i]];
        if (any_ple) ple_gather(g_, c_, win.data(), (int) win.size(), tokens[i], pos_[slots[i]], &ple[(size_t) i * d]);
    }
    for (int i = 0; i < T; ++i) {
        pos[i] = pos_[slots[i]];
        max_pos = std::max(max_pos, pos[i]);
        kv_->append(slots[i]);
    }
    ck(cudaMemcpyAsync(d_emb_, emb.data(), emb.size() * 4, cudaMemcpyHostToDevice, 0), "upload");
    if (any_ple) ck(cudaMemcpyAsync(d_ple_, ple.data(), ple.size() * 4, cudaMemcpyHostToDevice, 0), "upload");
    ck(cudaMemcpyAsync(d_slots_, slots.data(), (size_t) T * 4, cudaMemcpyHostToDevice, 0), "upload");
    ck(cudaMemcpyAsync(d_pos_, pos.data(), (size_t) T * 4, cudaMemcpyHostToDevice, 0), "upload");
    k_embed<<<dim3((d + 255) / 256, T), 256>>>(d_emb_, c_.hc, d, d_res_);
    for (auto & L : layers_) {
        if (L.ple) ple_forward(L.pw, c_, ws_, L.pst, d_slots_, d_ple_, d_res_, T);
        if (L.rec) rec_forward(L.rw, ws_, L.st, d_slots_, d_res_, T);
        else attn_forward(L.aw, ws_, aws_, kv_->dev(), d_slots_, d_pos_, d_res_, T, max_pos);
    }
    head_forward(head_, c_, ws_, d_res_, T);
    q6_forward(out_, ws_.curh, T, d_logits_);
    k_argmax<<<T, 1024>>>(d_logits_, c_.n_vocab, d_argmax_);
    ck(cudaGetLastError(), "step");
    // the only readback of a step (synchronizes)
    if (argmax) {
        argmax->resize(T);
        ck(cudaMemcpy(argmax->data(), d_argmax_, (size_t) T * 4, cudaMemcpyDeviceToHost), "argmax");
    }
    if (logits) {
        logits->resize((size_t) T * c_.n_vocab);
        ck(cudaMemcpy(logits->data(), d_logits_, logits->size() * 4, cudaMemcpyDeviceToHost), "logits");
    }
    for (int i = 0; i < T; ++i) {
        auto & win = window_[slots[i]];
        if (c_.ple_ngram > 0) {
            win.push_back(tokens[i]);
            if ((int) win.size() > c_.ple_ngram - 1) win.erase(win.begin());
        }
        ++pos_[slots[i]];
    }
}

void QwenGpu::fork(int src, int dst) {
    if (pos_[dst] != 0) throw std::logic_error("fork: destination slot is in use");
    // Recurrent state by value. The copies are enqueued on the stream every step uses, so
    // they are complete before any kernel of a later step can read the destination.
    for (auto & L : layers_) {
        if (L.rec) {
            const size_t nc = (size_t) (L.rw.K - 1) * L.rw.cd() * 4, ns = (size_t) L.rw.Hv * L.rw.Sd * L.rw.Sd * 4;
            ck(cudaMemcpyAsync((char *) L.st.conv + dst * nc, (char *) L.st.conv + src * nc, nc, cudaMemcpyDeviceToDevice, 0), "fork");
            ck(cudaMemcpyAsync((char *) L.st.s + dst * ns, (char *) L.st.s + src * ns, ns, cudaMemcpyDeviceToDevice, 0), "fork");
        }
        if (L.ple) {
            const size_t nh = (size_t) L.pw.hist * c_.hc_dim() * 4;
            ck(cudaMemcpyAsync((char *) L.pst.hist + dst * nh, (char *) L.pst.hist + src * nh, nh, cudaMemcpyDeviceToDevice, 0), "fork");
        }
    }
    kv_->fork(src, dst); // positional rows: page table only
    pos_[dst] = pos_[src];
    window_[dst] = window_[src];
}

void QwenGpu::release(int slot) {
    for (auto & L : layers_) {
        if (L.rec) {
            const size_t nc = (size_t) (L.rw.K - 1) * L.rw.cd() * 4, ns = (size_t) L.rw.Hv * L.rw.Sd * L.rw.Sd * 4;
            ck(cudaMemsetAsync((char *) L.st.conv + slot * nc, 0, nc, 0), "release");
            ck(cudaMemsetAsync((char *) L.st.s + slot * ns, 0, ns, 0), "release");
        }
        if (L.ple) {
            const size_t nh = (size_t) L.pw.hist * c_.hc_dim() * 4;
            ck(cudaMemsetAsync((char *) L.pst.hist + slot * nh, 0, nh, 0), "release");
        }
    }
    kv_->release(slot);
    pos_[slot] = 0;
    window_[slot].clear();
}

VramReport QwenGpu::vram() const {
    VramReport r;
    for (auto & L : layers_) {
        const MoeWeights & m = L.rec ? L.rw.moe : L.aw.moe;
        const size_t all = L.rec ? L.rw.bytes : L.aw.bytes;
        const size_t experts = m.up.bytes + m.gate.bytes + m.down.bytes;
        r.bytes["weights: expert matrices"] += experts;
        r.bytes["weights: router (float32)"] += (size_t) m.d * m.ne * 4;
        r.bytes["weights: other layer weights"] += all - experts - (size_t) m.d * m.ne * 4;
        if (L.rec) r.bytes["recurrent state (delta-net), all slots"] += L.st.bytes;
        if (L.ple) {
            r.bytes["weights: other layer weights"] += L.pw.bytes;
            r.bytes["recurrent state (PLE history), all slots"] += L.pst.bytes;
        }
    }
    r.bytes["weights: output projection and head mixer"] = out_.bytes + head_.down.bytes + head_.up.bytes;
    r.bytes["positional pages (K, V, indexer keys) + tables"] = kv_->bytes();
    r.bytes["compute workspace"] = ws_.bytes + aws_.bytes + io_bytes_;
    return r;
}

} // namespace housho::native::cuda
