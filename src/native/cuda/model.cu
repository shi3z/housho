#include "housho/native/cuda/model.h"
#include "housho/native/cuda/stream.h"
#include "housho/native/cuda/step_kernels.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "housho/native/layout.h"

#include <sys/mman.h>

#include <algorithm>
#include <cstdlib>
#include <map>
#include <unordered_map>
#include <list>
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
// Vectors uploaded by a captured step: a graph reads its pageable sources again at every launch.
std::list<std::vector<int>> g_keep_i;
std::list<std::vector<float>> g_keep_f;
const int * kept(const std::vector<int> & v) { return capturing() ? (g_keep_i.push_back(v), g_keep_i.back().data()) : v.data(); }
const float * kept(const std::vector<float> & v) { return capturing() ? (g_keep_f.push_back(v), g_keep_f.back().data()) : v.data(); }
double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// residual = hc copies of the token embedding
__global__ void k_embed(const float * emb, int hc, int d, float * res) {
    const int t = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d) return;
    const float v = emb[(size_t) t * d + i];
    for (int s = 0; s < hc; ++s) res[((size_t) t * hc + s) * d + i] = v;
}

// Token embedding rows as stored (Q8_0: float16 scale, 32 int8 per block) -> float32.
__global__ void k_embd_q8(const uint8_t * rows, size_t row_bytes, int d, float * out) {
    const int t = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d) return;
    const uint8_t * p = rows + (size_t) t * row_bytes + (size_t) (i / 32) * 34;
    const float sc = __half2float(__ushort_as_half((unsigned short) (p[0] | (p[1] << 8))));
    out[(size_t) t * d + i] = sc * (float) (signed char) p[2 + i % 32];
}

// Per-layer-embedding rows as stored (IQ4_NL: float16 scale, 32 4-bit codes per block) ->
// float32. idx < cache_rows: a row of the GPU cache; else a row uploaded in this step.
__global__ void k_ple_rows(const uint8_t * staging, const uint8_t * cache, const int * idx, const float * values, int H, int dim, int row_bytes, int cache_rows, float * out) {
    const int t = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= H * dim) return;
    const int h = i / dim, j = i % dim, id = idx[t * H + h];
    const uint8_t * p = (id < cache_rows ? cache + (size_t) id * row_bytes : staging + (size_t) (id - cache_rows) * row_bytes) + (j / 32) * 18;
    const float sc = __half2float(__ushort_as_half((unsigned short) (p[0] | (p[1] << 8))));
    const int k = j % 32;
    const int code = k < 16 ? p[2 + k] & 15 : p[2 + k - 16] >> 4;
    out[(size_t) t * H * dim + i] = sc * values[code];
}

// rows uploaded in this step that enter the cache (after k_ple_rows of the step)
__global__ void k_ple_install(const uint8_t * staging, uint8_t * cache, const int * inst, int row_bytes) {
    const int from = inst[2 * blockIdx.x], to = inst[2 * blockIdx.x + 1];
    if ((int) threadIdx.x < row_bytes) cache[(size_t) to * row_bytes + threadIdx.x] = staging[(size_t) from * row_bytes + threadIdx.x];
}

// the residuals of the tokens whose output is wanted, moved to the front
__global__ void k_take_rows(const float * res, const int * rows, int n, float * out) {
    const int t = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[(size_t) t * n + i] = res[(size_t) rows[t] * n + i];
}

// Sampling candidates of each token: every logit in the top bins of a 256-bin histogram below the maximum, at
// least `k` of them. Row layout in out: [count, ids[cap], values[cap] (float bits)]; count -1 when fewer than k
// logits lie within the histogram's range or more than cap pass (the caller then reads the whole row).
__global__ void k_candidates(const float * logits, int n, const int * argmax, int k, int cap, int * out) {
    __shared__ int hist[256];
    __shared__ int thr, cnt;
    const float * x = logits + (size_t) blockIdx.x * n;
    int * o = out + (size_t) blockIdx.x * (1 + 2 * cap);
    const float top = x[argmax[blockIdx.x]];
    const float width = 32.0f, scale = 256.0f / width;       // bin 0 is the top
    if (threadIdx.x < 256) hist[threadIdx.x] = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float d = top - x[i];
        if (d < width) atomicAdd(&hist[min(255, (int) (d * scale))], 1);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int acc = 0, b = 0;
        for (; b < 256; ++b) {
            acc += hist[b];
            if (acc >= k) break;
        }
        thr = (b == 256 || acc > cap) ? -1 : b;
        cnt = 0;
    }
    __syncthreads();
    if (thr >= 0) {
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            const float d = top - x[i];
            if (d < width && min(255, (int) (d * scale)) <= thr) {
                const int at = atomicAdd(&cnt, 1);
                if (at < cap) o[1 + at] = i, o[1 + cap + at] = __float_as_int(x[i]);
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) o[0] = thr < 0 ? -1 : cnt;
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

namespace {
EngineOptions legacy(int max_tokens, int n_slots, int max_positions, int kv_pages, int n_layers) {
    EngineOptions o;
    o.max_tokens = max_tokens, o.n_slots = n_slots, o.max_positions = max_positions, o.kv_pages = kv_pages, o.n_layers = n_layers;
    return o;
}
size_t up256(size_t n) { return (n + 255) / 256 * 256; }
} // namespace

QwenGpu::QwenGpu(const Gguf & g, int max_tokens, int n_slots, int max_positions, int kv_pages, int n_layers)
    : QwenGpu(g, legacy(max_tokens, n_slots, max_positions, kv_pages, n_layers)) {}

QwenGpu::QwenGpu(const Gguf & g, const EngineOptions & o) : g_(g), c_(QwenConfig::from(g)), max_tokens_(o.max_tokens), n_slots_(o.n_slots) { init(o); }

void QwenGpu::init(const EngineOptions & o) {
    const double t0 = now();
    const int n_slots = o.n_slots, max_tokens = o.max_tokens, max_positions = o.max_positions;
    n_layers_ = o.n_layers < 0 ? c_.n_layer : std::min(o.n_layers, c_.n_layer);
    n_bufs_ = o.n_state_bufs > 0 ? std::min(o.n_state_bufs, n_slots) : n_slots;
    state_evict_alone_ = o.state_evict_alone;
    { const char * e = getenv("HOUSHO_STATE_XFER_SYNC"); xfer_sync_ = e && atoi(e) != 0; }
    { const char * e = getenv("HOUSHO_STATE_SHARER_FIX"); sharer_fix_ = !(e && atoi(e) == 0); }   // 0: the behaviour before the fix, for the regression test
    if (n_bufs_ < 1) throw std::runtime_error("no state buffer");
    state_sim_ = o.state_sim;
    const char * env = getenv("HOUSHO_GDN_STATE");
    state_f16_ = o.state_f16 >= 0 ? o.state_f16 != 0 : !(env && std::string(env) == "f32");
    if (state_sim_) state_f16_ = false;
    layers_.resize(n_layers_);
    int n_attn = 0;
    for (int i = 0; i < c_.n_layer; ++i) n_attn += !c_.is_recurrent[i];
    for (int il = 0; il < n_layers_; ++il) {
        Layer & L = layers_[il];
        L.rec = c_.is_recurrent[il], L.ple = c_.is_ple[il];
        if (L.rec) L.rw = rec_upload(g_, c_, il);
        else L.aw = attn_upload(g_, c_, il);
        if (L.ple) L.pw = ple_upload(g_, c_, il);
        if (getenv("HOUSHO_LOAD_VERBOSE")) fprintf(stderr, "layer %d on the GPU (%.0f s)\n", il, now() - t0);
    }
    // One contiguous state buffer per resident sequence: all layers' convolution windows,
    // delta-net matrices and the per-layer-embedding history.
    std::vector<size_t> off_conv(n_layers_), off_s(n_layers_), off_hist(n_layers_);
    size_t at = 0;
    for (int il = 0; il < n_layers_; ++il) {
        Layer & L = layers_[il];
        if (L.rec) {
            off_conv[il] = at, at += up256((size_t) (L.rw.K - 1) * L.rw.cd() * 4);
            off_s[il] = at, at += up256((size_t) L.rw.Hv * L.rw.Sd * L.rw.Sd * (state_f16_ ? 2 : 4));
        }
        if (L.ple) off_hist[il] = at, at += up256((size_t) L.pw.hist * c_.hc_dim() * 4);
    }
    state_bytes_ = at;
    size_t arena_bytes = 0;
    arena_ = dalloc<char>((size_t) n_bufs_ * state_bytes_, arena_bytes);
    d_sim_ = dalloc<int>(n_bufs_, io_bytes_);
    ck(cudaMemset(d_sim_, 0, (size_t) n_bufs_ * 4), "memset");
    for (int il = 0; il < n_layers_; ++il) {
        Layer & L = layers_[il];
        if (L.rec) {
            L.st.n_slots = n_bufs_;
            L.st.conv = (float *) (arena_ + off_conv[il]);
            L.st.s = arena_ + off_s[il];
            L.st.stride_conv = L.st.stride_s = state_bytes_;
            L.st.half = state_f16_;
            L.st.sim = state_sim_ ? d_sim_ : nullptr;
        }
        if (L.ple) {
            L.pst.n_slots = n_bufs_;
            L.pst.hist = (float *) (arena_ + off_hist[il]);
            L.pst.stride = state_bytes_;
        }
    }
    sbuf_.assign(n_slots, -1);
    host_.assign(n_slots, nullptr);
    last_used_.assign(n_slots, 0);
    slot_state_evictions_.assign((size_t) n_slots, 0);
    slot_state_reloads_.assign((size_t) n_slots, 0);
    sim_mode_.assign(n_slots, 0);
    ref_.assign(n_bufs_, 0);
    buf_wait_.assign(n_bufs_, 0);
    buf_event_.resize(n_bufs_);
    for (int b = n_bufs_ - 1; b >= 0; --b) {
        free_bufs_.push_back(b);
        cudaEvent_t e;
        ck(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "event");
        buf_event_[b] = e;
    }
    cudaStream_t xs;
    ck(cudaStreamCreateWithFlags(&xs, cudaStreamNonBlocking), "stream");
    xfer_ = xs;
    cudaEvent_t e0;
    ck(cudaEventCreateWithFlags(&e0, cudaEventDisableTiming), "event");
    ev0_ = e0;

    size_t hb = 0;
    head_ = head_upload(g_, hb);
    out_ = q6_upload(g_.get("output.weight"));
    const MoeWeights & moe = layers_[0].rec ? layers_[0].rw.moe : layers_[0].aw.moe;
    ws_ = layer_workspace(c_, moe, max_tokens);
    for (auto & L : layers_)
        if (!L.rec) {
            aws_ = attn_workspace(L.aw, max_tokens, max_positions);
            break;
        }
    kv_ = new KvManager(n_attn, c_.head_dim * c_.n_head_kv, c_.idx_dim, o.kv_pages, n_slots, max_positions, 64, o.kv_host_pages, xfer_);
    if (o.kv_poison || (getenv("HOUSHO_KV_POISON") && atoi(getenv("HOUSHO_KV_POISON")))) kv_->set_poison(true);   // the variable: for runs through other tools (profiler)
    if (o.kv_disk_pages > 0 && o.kv_host_pages > 0) kv_->enable_disk(o.kv_disk_path.c_str(), o.kv_disk_pages);
    pos_.assign(n_slots, 0);
    window_.resize(n_slots);
    const size_t T = max_tokens;
    d_emb_ = dalloc<float>(T * c_.n_embd, io_bytes_);
    d_ple_ = dalloc<float>(T * c_.n_embd, io_bytes_);
    d_res_ = dalloc<float>(T * c_.hc_dim(), io_bytes_);
    max_outputs_ = o.max_outputs > 0 ? std::min(o.max_outputs, max_tokens) : max_tokens;
    d_logits_ = dalloc<float>((size_t) max_outputs_ * c_.n_vocab, io_bytes_);
    d_res_out_ = dalloc<float>((size_t) max_outputs_ * c_.hc_dim(), io_bytes_);
    d_run_start_ = dalloc<int>(T, io_bytes_);
    d_run_len_ = dalloc<int>(T, io_bytes_);
    d_run_buf_ = dalloc<int>(T, io_bytes_);
    d_want_ = dalloc<int>(T, io_bytes_);
    d_slots_ = dalloc<int>(T, io_bytes_);
    d_sbuf_ = dalloc<int>(T, io_bytes_);
    d_pos_ = dalloc<int>(T, io_bytes_);
    d_argmax_ = dalloc<int>(T, io_bytes_);
    d_cand_ = dalloc<int>((size_t) max_outputs_ * (1 + 2 * kCandCap), io_bytes_);
    io_bytes_ += hb;
    // embedding rows as stored, pinned staging on the host, row cache on the GPU
    {
        const GTensor & te = g_.get("token_embd.weight");
        if (te.type != GType::Q8_0 || c_.n_embd % 32) throw std::runtime_error("token embedding is expected as Q8_0");
        embd_row_ = (size_t) c_.n_embd / 32 * 34;
        ple_heads_ = c_.ple_heads();
        bool any_ple = false;
        for (auto & L : layers_) any_ple |= L.ple;
        if (any_ple) {
            const GTensor & pt = g_.get("per_layer_token_embd.weight");
            if (pt.type != GType::IQ4_NL || c_.ple_dim % 32) throw std::runtime_error("per-layer embedding table is expected as IQ4_NL");
            ple_row_ = (size_t) c_.ple_dim / 32 * 18;
        }
        const char * env = getenv("HOUSHO_EMB_MODE");
        emb_mode_ = o.emb_mode >= 0 ? o.emb_mode : env ? atoi(env) : 1;
        cache_rows_ = (size_t) 1 << o.ple_cache_log2;
        const size_t refs = T * (size_t) std::max(ple_heads_, 1);
        void * p = nullptr;
        ck(cudaHostAlloc(&p, T * embd_row_, cudaHostAllocDefault), "pinned"), h_embd_ = (uint8_t *) p;
        ck(cudaHostAlloc(&p, refs * std::max<size_t>(ple_row_, 1), cudaHostAllocDefault), "pinned"), h_rows_ = (uint8_t *) p;
        ck(cudaHostAlloc(&p, refs * 4, cudaHostAllocDefault), "pinned"), h_idx_ = (int *) p;
        ck(cudaHostAlloc(&p, refs * 8, cudaHostAllocDefault), "pinned"), h_inst_ = (int *) p;
        d_embd_raw_ = dalloc<uint8_t>(T * embd_row_, io_bytes_);
        d_rows_ = dalloc<uint8_t>(refs * std::max<size_t>(ple_row_, 1), io_bytes_);
        d_idx_ = dalloc<int>(refs, io_bytes_);
        d_inst_ = dalloc<int>(refs * 2, io_bytes_);
        d_cache_ = dalloc<uint8_t>(cache_rows_ * std::max<size_t>(ple_row_, 1), io_bytes_);
        d_iq4_ = dalloc<float>(16, io_bytes_);
        float vals[16];
        for (int i = 0; i < 16; ++i) vals[i] = (float) iq4nl_values()[i];
        ck(cudaMemcpy(d_iq4_, vals, sizeof(vals), cudaMemcpyHostToDevice), "upload");
        cache_tag_.assign(cache_rows_, ~0ull);
        cache_step_.assign(cache_rows_, -1);
        if (any_ple) {
            const GTensor & pt = g_.get("per_layer_token_embd.weight");
            madvise((void *) ((uintptr_t) pt.data & ~(uintptr_t) 4095), pt.nbytes, MADV_RANDOM);
        }
    }
    load_seconds = now() - t0;
}

// ---- compute stream and graph capture (see stream.h)
namespace {
cudaStream_t g_hs = nullptr;
bool g_hs_init = false, g_cap = false;
cudaGraph_t g_graph = nullptr;
cudaGraphExec_t g_exec = nullptr;
}
cudaStream_t hs() {
    if (!g_hs_init) {
        g_hs_init = true;
        const char * e = getenv("HOUSHO_STREAM");
        if (e && atoi(e)) ck(cudaStreamCreate(&g_hs), "stream");
    }
    return g_hs;
}
bool capturing() { return g_cap; }
void set_capturing(bool on) { g_cap = on; }
void graph_begin() {
    if (!hs()) throw std::runtime_error("graph capture needs HOUSHO_STREAM=1");
    ck(cudaStreamBeginCapture(hs(), cudaStreamCaptureModeGlobal), "begin capture");
    g_cap = true;
}
size_t graph_end() {
    g_cap = false;
    ck(cudaStreamEndCapture(hs(), &g_graph), "end capture");
    size_t n = 0;
    ck(cudaGraphGetNodes(g_graph, nullptr, &n), "graph nodes");
    ck(cudaGraphInstantiate(&g_exec, g_graph, 0), "instantiate graph");
    return n;
}
void graph_launch() { ck(cudaGraphLaunch(g_exec, hs()), "launch graph"); }

bool moe_measuring();
// ---- HOUSHO_GRAPH=1 (with HOUSHO_STREAM=1): the kernels of a decode step, from the embedding to the argmax, are
// captured once per step shape and launched as one graph afterwards. Uploads, page bookkeeping, state transfers and
// the readback stay outside, dispatched as before, so every device buffer the kernels read is current at launch.
// The shape is everything the launches take by value: tokens, runs, outputs, and per attention layer the values of
// attn_shape(). Pointers are those of the engine's fixed workspaces.
namespace {
struct StepGraph {
    cudaGraph_t g = nullptr;
    cudaGraphExec_t e = nullptr;
    uint64_t last = 0;
    size_t nodes = 0;
};
std::map<std::vector<long>, StepGraph> g_step_graphs;
uint64_t g_graph_clock = 0;
GraphStats g_graph_stats;
int graph_mode() {
    static const int m = [] { const char * e = getenv("HOUSHO_GRAPH"); return e ? atoi(e) : 0; }();
    return m;
}
int graph_cache_max() {
    static const int m = [] { const char * e = getenv("HOUSHO_GRAPH_CACHE"); return e ? std::max(1, atoi(e)) : 64; }();
    return m;
}
} // namespace
const GraphStats & graph_stats() { return g_graph_stats; }
template <class F> static void run_step_graph(const std::vector<long> & key, F && body) {
    GraphStats & st = g_graph_stats;
    auto it = g_step_graphs.find(key);
    if (it == g_step_graphs.end()) {
        if ((int) g_step_graphs.size() >= graph_cache_max()) {
            auto old = g_step_graphs.begin();
            for (auto j = g_step_graphs.begin(); j != g_step_graphs.end(); ++j) if (j->second.last < old->second.last) old = j;
            cudaGraphExecDestroy(old->second.e), cudaGraphDestroy(old->second.g);
            g_step_graphs.erase(old);
            ++st.evictions;
        }
        size_t free0 = 0, free1 = 0, total = 0;
        cudaMemGetInfo(&free0, &total);
        const double t0 = now();
        StepGraph sg;
        ck(cudaStreamBeginCapture(hs(), cudaStreamCaptureModeGlobal), "begin capture");
        try {
            body();
        } catch (...) {
            cudaStreamEndCapture(hs(), &sg.g);
            if (sg.g) cudaGraphDestroy(sg.g);
            throw;
        }
        ck(cudaStreamEndCapture(hs(), &sg.g), "end capture");
        ck(cudaGraphGetNodes(sg.g, nullptr, &sg.nodes), "graph nodes");
        ck(cudaGraphInstantiate(&sg.e, sg.g, 0), "instantiate graph");
        st.capture_s += now() - t0;
        cudaMemGetInfo(&free1, &total);
        if (free0 > free1) st.vram_bytes += free0 - free1;
        ++st.captures;
        st.nodes = sg.nodes;
        it = g_step_graphs.emplace(key, sg).first;
        st.cached = (long) g_step_graphs.size();
        st.cached_max = std::max(st.cached_max, st.cached);
    } else {
        ++st.reuses;
    }
    it->second.last = ++g_graph_clock;
    const double t1 = now();
    ck(cudaGraphLaunch(it->second.e, hs()), "launch graph");
    st.launch_s += now() - t1;
    ++st.launches;
}

// ---- virtual recurrent state

// Any use of a buffer on the compute stream is ordered after its last transfer.
void QwenGpu::sync0(int b) {
    if (!buf_wait_[b] || capturing()) return;
    ck(cudaStreamWaitEvent(hs(), (cudaEvent_t) buf_event_[b], 0), "wait event");
    buf_wait_[b] = 0;
}

void QwenGpu::unref_buf(int b) {
    if (--ref_[b] == 0) free_bufs_.push_back(b);
}

// Comparison only (HOUSHO_STATE_XFER_SYNC=1): the transfer just started is waited for here, so nothing overlaps it.
void QwenGpu::xfer_wait() {
    if (!xfer_sync_) return;
    const double t = now();
    ck(cudaStreamSynchronize((cudaStream_t) xfer_), "synchronize");
    sstats_.sync_wait_s += now() - t;
    ++sstats_.sync_waits;
}

void QwenGpu::evict(int slot) {
    kv_->evict(slot);                                            // positional pages (a no-op without the host tier)
    evict_state(slot);
}

void QwenGpu::evict_state(int slot) {
    const int b = sbuf_[slot];
    if (b < 0) return;
    void * h = nullptr;
    if (!free_host_.empty()) {
        h = free_host_.back();
        free_host_.pop_back();
    } else {
        ck(cudaHostAlloc(&h, state_bytes_, cudaHostAllocDefault), "pinned host memory");
        sstats_.host_pinned_bytes += state_bytes_;
    }
    // after everything already enqueued on the compute stream, on the transfer stream
    sync0(b);
    ck(cudaEventRecord((cudaEvent_t) ev0_, hs()), "event");
    ck(cudaStreamWaitEvent((cudaStream_t) xfer_, (cudaEvent_t) ev0_, 0), "wait event");
    ck(cudaMemcpyAsync(h, arena_ + (size_t) b * state_bytes_, state_bytes_, cudaMemcpyDeviceToHost, (cudaStream_t) xfer_), "evict");
    ck(cudaEventRecord((cudaEvent_t) buf_event_[b], (cudaStream_t) xfer_), "event");
    buf_wait_[b] = 1; // the buffer may be reused on the compute stream only after the copy
    host_[slot] = h;
    sbuf_[slot] = -1;
    unref_buf(b);
    ++sstats_.evictions;
    ++slot_state_evictions_[(size_t) slot];
    sstats_.bytes_d2h += state_bytes_;
    xfer_wait();
}

int QwenGpu::acquire_buf(const std::vector<int> * keep) {
    if (free_bufs_.empty()) {
        // evict the least recently used resident state that is not needed now
        int victim = -1;
        for (int s = 0; s < n_slots_; ++s) {
            if (sbuf_[s] < 0) continue;
            if (keep && std::find(keep->begin(), keep->end(), s) != keep->end()) continue;
            if (victim < 0 || last_used_[s] < last_used_[victim]) victim = s;
        }
        // evicting a slot that shares its buffer frees nothing; take them in turn
        while (victim >= 0 && free_bufs_.empty()) {
            if (state_evict_alone_) evict_state(victim); else evict(victim);
            victim = -1;
            if (!free_bufs_.empty()) break;
            for (int s = 0; s < n_slots_; ++s) {
                if (sbuf_[s] < 0) continue;
                if (keep && std::find(keep->begin(), keep->end(), s) != keep->end()) continue;
                if (victim < 0 || last_used_[s] < last_used_[victim]) victim = s;
            }
        }
        if (free_bufs_.empty()) {
            // the reason must be readable from the message: who holds the buffers, and whether one is held by nobody
            std::vector<int> held(n_bufs_, 0), kd;
            int resident = 0, resident_keep = 0, ref_sum = 0, ref_max = 0, orphan = 0;
            for (int s = 0; s < n_slots_; ++s) {
                if (sbuf_[s] < 0) continue;
                ++resident, ++held[sbuf_[s]];
                if (keep && std::find(keep->begin(), keep->end(), s) != keep->end()) ++resident_keep;
            }
            if (keep) { kd = *keep; std::sort(kd.begin(), kd.end()); kd.erase(std::unique(kd.begin(), kd.end()), kd.end()); }
            for (int b = 0; b < n_bufs_; ++b) ref_sum += ref_[b], ref_max = std::max(ref_max, ref_[b]), orphan += ref_[b] != held[b];
            throw std::runtime_error("no recurrent state buffer can be freed (buffers " + std::to_string(n_bufs_) + ", slots resident " + std::to_string(resident) +
                                     ", of them in this step " + std::to_string(resident_keep) + ", slots in this step " + std::to_string(kd.size()) + ", references " +
                                     std::to_string(ref_sum) + ", most on one buffer " + std::to_string(ref_max) + ", buffers whose count differs from their slots " +
                                     std::to_string(orphan) + ")");
        }
    }
    const int b = free_bufs_.back();
    free_bufs_.pop_back();
    ref_[b] = 1;
    return b;
}

void QwenGpu::make_resident(int slot, const std::vector<int> * keep) {
    if (sbuf_[slot] >= 0) return;
    const int b = acquire_buf(keep);
    char * dst = arena_ + (size_t) b * state_bytes_;
    if (host_[slot]) {
        // The transfer stream is first in, first out: this copy follows the eviction that
        // wrote the host buffer and any eviction still reading buffer b. It must also follow
        // compute-stream work on b that is already enqueued (b may just have been released).
        ck(cudaEventRecord((cudaEvent_t) ev0_, hs()), "event");
        ck(cudaStreamWaitEvent((cudaStream_t) xfer_, (cudaEvent_t) ev0_, 0), "wait event");
        ck(cudaMemcpyAsync(dst, host_[slot], state_bytes_, cudaMemcpyHostToDevice, (cudaStream_t) xfer_), "reload");
        ck(cudaEventRecord((cudaEvent_t) buf_event_[b], (cudaStream_t) xfer_), "event");
        buf_wait_[b] = 1;
        free_host_.push_back(host_[slot]); // a later eviction into it is behind this copy on the same stream
        host_[slot] = nullptr;
        ++sstats_.reloads;
        ++slot_state_reloads_[(size_t) slot];
        sstats_.bytes_h2d += state_bytes_;
        xfer_wait();
    } else {
        sync0(b);
        ck(cudaMemsetAsync(dst, 0, state_bytes_, 0), "zero state");
        ++sstats_.zero_inits;
    }
    sbuf_[slot] = b;
}

bool QwenGpu::prefetch_if_free(int slot) {
    if (state_evict_alone_ && sbuf_[slot] < 0 && free_bufs_.empty()) return false;   // no state buffer without pushing a state out
    if (!kv_->restore_if_free(slot)) return false;
    std::vector<int> keep = {slot};
    make_resident(slot, &keep);
    last_used_[slot] = ++clock_;
    return true;
}

void QwenGpu::kv_poll() { kv_->poll(); }
void QwenGpu::kv_privatize(int slot) { kv_->privatize(slot); }

void QwenGpu::prefetch(int slot) {
    kv_->restore(slot, false);       // only into free pages: a prefetch never pushes another sequence out; all or nothing
    std::vector<int> keep = {slot};
    make_resident(slot, &keep);
    last_used_[slot] = ++clock_;
}

void QwenGpu::set_emb_mode(int m) {
    if (m < 0 || m > 2) throw std::logic_error("set_emb_mode: 0, 1 or 2");
    emb_mode_ = m;
    std::fill(cache_tag_.begin(), cache_tag_.end(), ~0ull); // an empty cache: nothing is assumed from another mode
}

double QwenGpu::ple_table_in_ram() const {
    const GTensor * pt = g_.find("per_layer_token_embd.weight");
    if (!pt) return 0;
    const uintptr_t a = (uintptr_t) pt->data & ~(uintptr_t) 4095;
    const size_t len = (uintptr_t) pt->data + pt->nbytes - a, pages = (len + 4095) / 4096;
    std::vector<unsigned char> v(pages);
    if (mincore((void *) a, len, v.data()) != 0) return -1;
    size_t in = 0;
    for (unsigned char x : v) in += x & 1;
    return (double) in / (double) pages;
}

void QwenGpu::set_state_sim(const std::vector<int> & mode_of_slot) {
    if (!state_sim_) throw std::logic_error("set_state_sim: the engine was not created with state_sim");
    sim_mode_ = mode_of_slot;
    sim_mode_.resize(n_slots_, 0);
}

QwenGpu::~QwenGpu() { delete kv_; }

void QwenGpu::synchronize() { ck(cudaDeviceSynchronize(), "synchronize"); }

void QwenGpu::step(const std::vector<int32_t> & tokens, const std::vector<int> & slots, std::vector<int32_t> * argmax, std::vector<float> * logits) {
    decode(tokens, slots, {}, argmax, logits);
}

void QwenGpu::decode(const std::vector<int32_t> & tokens, const std::vector<int> & slots, const std::vector<char> & want, std::vector<int32_t> * argmax,
                     std::vector<float> * logits) {
    const int T = (int) tokens.size(), d = c_.n_embd;
    if (T == 0) return;
    const double t_enq = now();
    if (T > max_tokens_ || slots.size() != tokens.size() || (!want.empty() && want.size() != tokens.size())) throw std::runtime_error("decode: bad batch");
    // runs of consecutive tokens of one slot; a slot has one run per step
    std::vector<int> run_start, run_len, run_slot, pos(T), out_rows;
    {
        std::vector<char> seen(n_slots_, 0);
        for (int i = 0; i < T; ++i) {
            if (i == 0 || slots[i] != slots[i - 1]) {
                if (seen[slots[i]]) throw std::runtime_error("decode: the tokens of a slot must be consecutive");
                seen[slots[i]] = 1;
                run_start.push_back(i), run_len.push_back(0), run_slot.push_back(slots[i]);
            }
            pos[i] = pos_[slots[i]] + run_len.back()++;
            if (want.empty() || want[i]) out_rows.push_back(i);
        }
    }
    const int R = (int) run_start.size(), n_out = (int) out_rows.size();
    if (R > n_bufs_) throw std::runtime_error("decode: more sequences in one step than state buffers");
    if (n_out > max_outputs_) throw std::runtime_error("decode: more outputs than max_outputs");
    // Positional pages: the step is refused here, before anything is changed, if its sequences and their new
    // positions cannot be on the GPU together. Past this point no allocation of the step can fail.
    if (!kv_->step_fits(run_slot, run_len)) throw std::runtime_error("kv pool: the step does not fit (its sequences and new positions need more pages than the pool can free)");
    // host side: embedding rows from the mapped file, page tables, positions
    const double t_prep = now();
    const GTensor & te = g_.get("token_embd.weight");
    std::vector<float> emb, ple;
    bool any_ple = false;
    for (auto & L : layers_) any_ple |= L.ple;
    int max_pos = 0, n_staged = 0, n_inst = 0;
    const int H = ple_heads_;
    ++step_id_;
    // the tokens before each token (for the n-gram rows): the slot's window, then the run so far
    const int nw = std::max(c_.ple_ngram - 1, 0);
    std::vector<int32_t> wins((size_t) T * std::max(nw, 1));
    std::vector<int> wlen(T, 0);
    for (int r = 0; r < R; ++r) {
        std::vector<int32_t> w = window_[run_slot[r]];
        for (int k = 0; k < run_len[r]; ++k) {
            const int i = run_start[r] + k;
            wlen[i] = (int) w.size();
            std::copy(w.begin(), w.end(), wins.begin() + (size_t) i * std::max(nw, 1));
            if (nw > 0) {
                w.push_back(tokens[i]);
                if ((int) w.size() > nw) w.erase(w.begin());
            }
        }
    }
    if (emb_mode_ == 0) {
        emb.resize((size_t) T * d);
        if (any_ple) ple.resize((size_t) T * d);
#pragma omp parallel for
        for (int i = 0; i < T; ++i) {
            dequantize(te, (uint64_t) tokens[i] * d, d, &emb[(size_t) i * d]);
            if (any_ple) ple_gather(g_, c_, &wins[(size_t) i * std::max(nw, 1)], wlen[i], tokens[i], pos[i], &ple[(size_t) i * d]);
        }
        h2d_input_bytes += emb.size() * 4 + ple.size() * 4;
    } else {
        for (int i = 0; i < T; ++i) memcpy(h_embd_ + (size_t) i * embd_row_, te.data + (size_t) tokens[i] * embd_row_, embd_row_);
        h2d_input_bytes += (size_t) T * embd_row_;
        if (any_ple) {
            const GTensor & pt = g_.get("per_layer_token_embd.weight");
            std::vector<uint64_t> rows((size_t) T * H);
            for (int i = 0; i < T; ++i) ple_rows(c_, &wins[(size_t) i * std::max(nw, 1)], wlen[i], tokens[i], pos[i], &rows[(size_t) i * H]);
            ple_refs += (long) rows.size();
            if (emb_mode_ == 1) {
                for (size_t r = 0; r < rows.size(); ++r) {
                    memcpy(h_rows_ + r * ple_row_, pt.data + rows[r] * ple_row_, ple_row_);
                    h_idx_[r] = (int) (cache_rows_ + r);
                }
                n_staged = (int) rows.size();
            } else {
                std::unordered_map<uint64_t, int> staged;
                const int shift = 64 - (int) __builtin_ctzll(cache_rows_);
                for (size_t r = 0; r < rows.size(); ++r) {
                    const uint64_t row = rows[r];
                    const size_t slot = (size_t) ((row * 0x9e3779b97f4a7c15ull) >> shift);
                    if (cache_tag_[slot] == row && cache_step_[slot] != step_id_) {
                        h_idx_[r] = (int) slot; // in the cache since an earlier step
                        ++ple_cache_hits;
                        continue;
                    }
                    auto it = staged.find(row);
                    if (it != staged.end()) {
                        h_idx_[r] = (int) cache_rows_ + it->second; // uploaded once per step
                        continue;
                    }
                    memcpy(h_rows_ + (size_t) n_staged * ple_row_, pt.data + row * ple_row_, ple_row_);
                    h_idx_[r] = (int) cache_rows_ + n_staged;
                    staged.emplace(row, n_staged);
                    if (cache_step_[slot] != step_id_) { // the first new row of a step takes the cache entry
                        cache_tag_[slot] = row;
                        cache_step_[slot] = step_id_;
                        h_inst_[2 * n_inst] = n_staged, h_inst_[2 * n_inst + 1] = (int) slot;
                        ++n_inst;
                    }
                    ++n_staged;
                }
            }
            ple_rows_uploaded += n_staged;
            h2d_input_bytes += (size_t) n_staged * ple_row_ + rows.size() * 4 + (size_t) n_inst * 8;
        }
    }
    host_prep_seconds += now() - t_prep;
    // recurrent state: resident, and private to the slot before it is updated
    std::vector<int> sb(R);
    for (int i = 0; i < R; ++i) {
        const int s = run_slot[i];
        make_resident(s, &slots);
        if (sharer_fix_ && ref_[sbuf_[s]] > 1 && free_bufs_.empty()) {
            // No buffer for a private copy. Slots outside this step that share the buffer give it up first:
            // evicting one of them frees no buffer (acquire_buf would then find no victim and fail), but once
            // they are all out, s owns the buffer and needs no copy. Sharers inside the step keep theirs; the
            // seat count guarantees a free buffer or another victim for them.
            for (int t = 0; t < n_slots_ && ref_[sbuf_[s]] > 1; ++t) {
                if (t == s || sbuf_[t] != sbuf_[s]) continue;
                if (std::find(slots.begin(), slots.end(), t) != slots.end()) continue;
                if (state_evict_alone_) evict_state(t); else evict(t);
            }
        }
        if (ref_[sbuf_[s]] > 1) {
            const int ob = sbuf_[s], nb = acquire_buf(&slots);
            sync0(ob), sync0(nb);
            ck(cudaMemcpyAsync(arena_ + (size_t) nb * state_bytes_, arena_ + (size_t) ob * state_bytes_, state_bytes_, cudaMemcpyDeviceToDevice, hs()), "private state copy");
            --ref_[ob]; // still referenced by another slot
            sbuf_[s] = nb;
            ++sstats_.private_copies;
            sstats_.bytes_d2d += state_bytes_;
        }
        sync0(sbuf_[s]);
        sb[i] = sbuf_[s];
        last_used_[s] = ++clock_;
    }
    if (state_sim_) {
        std::vector<int> sim(n_bufs_, 0);
        for (int i = 0; i < R; ++i) sim[sb[i]] = sim_mode_[run_slot[i]];
        ck(cudaMemcpy(d_sim_, sim.data(), (size_t) n_bufs_ * 4, cudaMemcpyHostToDevice), "upload");
    }
    kv_->begin_step(run_slot);                                  // none of the step's sequences can be a victim from here on
    for (int i = 0; i < R; ++i) kv_->use(run_slot[i]);          // positional pages of the step's sequences: on the GPU, transfers awaited
    for (int i = 0; i < T; ++i) {
        max_pos = std::max(max_pos, pos[i]);
        kv_->append(slots[i]);
    }
    ck(cudaMemcpyAsync(d_run_start_, kept(run_start), (size_t) R * 4, cudaMemcpyHostToDevice, hs()), "upload");
    ck(cudaMemcpyAsync(d_run_len_, kept(run_len), (size_t) R * 4, cudaMemcpyHostToDevice, hs()), "upload");
    ck(cudaMemcpyAsync(d_run_buf_, kept(sb), (size_t) R * 4, cudaMemcpyHostToDevice, hs()), "upload");
    const Runs runs{R, d_run_start_, d_run_len_, d_run_buf_};
    if (emb_mode_ == 0) {
        ck(cudaMemcpyAsync(d_emb_, kept(emb), emb.size() * 4, cudaMemcpyHostToDevice, hs()), "upload");
        if (any_ple) ck(cudaMemcpyAsync(d_ple_, kept(ple), ple.size() * 4, cudaMemcpyHostToDevice, hs()), "upload");
    } else {
        // pinned sources: these copies are asynchronous; the buffers are not reused before
        // the readback at the end of the step
        ck(cudaMemcpyAsync(d_embd_raw_, h_embd_, (size_t) T * embd_row_, cudaMemcpyHostToDevice, hs()), "upload");
        k_embd_q8<<<dim3((d + 255) / 256, T), 256, 0, hs()>>>(d_embd_raw_, embd_row_, d, d_emb_);
        if (any_ple) {
            if (n_staged) ck(cudaMemcpyAsync(d_rows_, h_rows_, (size_t) n_staged * ple_row_, cudaMemcpyHostToDevice, hs()), "upload");
            ck(cudaMemcpyAsync(d_idx_, h_idx_, (size_t) T * H * 4, cudaMemcpyHostToDevice, hs()), "upload");
            k_ple_rows<<<dim3((H * c_.ple_dim + 255) / 256, T), 256, 0, hs()>>>(d_rows_, d_cache_, d_idx_, d_iq4_, H, c_.ple_dim, (int) ple_row_, (int) cache_rows_, d_ple_);
            if (n_inst) {
                ck(cudaMemcpyAsync(d_inst_, h_inst_, (size_t) n_inst * 8, cudaMemcpyHostToDevice, hs()), "upload");
                k_ple_install<<<n_inst, 128, 0, hs()>>>(d_rows_, d_cache_, d_inst_, (int) ple_row_);
            }
        }
    }
    ck(cudaMemcpyAsync(d_slots_, kept(slots), (size_t) T * 4, cudaMemcpyHostToDevice, hs()), "upload");
    ck(cudaMemcpyAsync(d_pos_, kept(pos), (size_t) T * 4, cudaMemcpyHostToDevice, hs()), "upload");
    // only the wanted tokens go through the head and the output projection (the row list is uploaded before the kernels)
    if (n_out > 0 && n_out != T) ck(cudaMemcpyAsync(d_want_, kept(out_rows), (size_t) n_out * 4, cudaMemcpyHostToDevice, hs()), "upload");
    auto kernels = [&] {
        k_embed<<<dim3((d + 255) / 256, T), 256, 0, hs()>>>(d_emb_, c_.hc, d, d_res_);
        for (auto & L : layers_) {
            if (L.ple) ple_forward(L.pw, c_, ws_, L.pst, runs, d_ple_, d_res_, T);
            if (L.rec) rec_forward(L.rw, ws_, L.st, runs, d_res_, T);
            else attn_forward(L.aw, ws_, aws_, kv_->dev(), d_slots_, d_pos_, d_res_, T, max_pos, &runs);
        }
        if (n_out > 0) {
            const float * res = d_res_;
            if (n_out != T) {
                k_take_rows<<<dim3((c_.hc_dim() + 255) / 256, n_out), 256, 0, hs()>>>(d_res_, d_want_, c_.hc_dim(), d_res_out_);
                res = d_res_out_;
            }
            head_forward(head_, c_, ws_, res, n_out);
            q6_forward(out_, ws_.curh, n_out, d_logits_);
            k_argmax<<<n_out, 1024, 0, hs()>>>(d_logits_, c_.n_vocab, d_argmax_);
        }
    };
    if (graph_mode() > 0 && hs() && !capturing() && !state_sim_ && !moe_measuring()) {
        std::vector<long> key = {(long) (uintptr_t) this, T, R, n_out};
        for (auto & L : layers_) {
            if (L.rec) continue;
            const AttnShape sh = attn_shape(L.aw, aws_, max_pos);
            key.insert(key.end(), {sh.dense, sh.nb_now, sh.vis512, sh.n_chunk});
        }
        run_step_graph(key, kernels);
    } else {
        kernels();
    }
    last_n_out_ = n_out;
    cand_ready_ = false;
    ck(cudaGetLastError(), "step");
    const double t_rb = now();
    enqueue_seconds += t_rb - t_enq;
    // the only readback of a step (synchronizes)
    if (capturing()) {
        // nothing runs during a capture; the caller synchronizes after launching the graph
    } else if (argmax) {
        argmax->resize(n_out);
        if (n_out) ck(cudaMemcpy(argmax->data(), d_argmax_, (size_t) n_out * 4, cudaMemcpyDeviceToHost), "argmax");
        if (n_out) { ++argmax_readbacks; argmax_readback_bytes += (size_t) n_out * 4; }
    } else {
        ck(cudaStreamSynchronize(hs()), "synchronize"); // the pinned staging buffers are reused by the next step
    }
    if (logits && !capturing()) {
        logits->resize((size_t) n_out * c_.n_vocab);
        if (n_out) ck(cudaMemcpy(logits->data(), d_logits_, logits->size() * 4, cudaMemcpyDeviceToHost), "logits");
    }
    readback_seconds += now() - t_rb;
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
    if (pos_[dst] != 0 || sbuf_[dst] >= 0 || host_[dst]) throw std::logic_error("fork: destination slot is in use");
    // Recurrent state: share the buffer; step() copies before the first update by either side.
    std::vector<int> keep = {src};
    make_resident(src, &keep);
    sbuf_[dst] = sbuf_[src];
    ++ref_[sbuf_[src]];
    last_used_[dst] = last_used_[src];
    kv_->fork(src, dst); // positional rows: page table only
    pos_[dst] = pos_[src];
    window_[dst] = window_[src];
    ++sstats_.forks;
}

void QwenGpu::release(int slot) {
    if (sbuf_[slot] >= 0) unref_buf(sbuf_[slot]);
    sbuf_[slot] = -1;
    if (host_[slot]) free_host_.push_back(host_[slot]);
    host_[slot] = nullptr;
    kv_->release(slot);
    pos_[slot] = 0;
    window_[slot].clear();
}

// Candidates for sampling of every output row of the last step, computed on the first request of a step and
// read back in one small copy (about 4 KiB per row instead of the whole vocabulary).
const int32_t * QwenGpu::candidates(int row, int k) {
    if (row < 0 || row >= last_n_out_ || k > kCandK) return nullptr;
    if (!cand_ready_) {
        const double t_c = now();
        k_candidates<<<last_n_out_, 1024, 0, hs()>>>(d_logits_, c_.n_vocab, d_argmax_, kCandK, kCandCap, d_cand_);
        cand_host_.resize((size_t) last_n_out_ * (1 + 2 * kCandCap));
        ck(cudaMemcpy(cand_host_.data(), d_cand_, cand_host_.size() * 4, cudaMemcpyDeviceToHost), "candidates");
        cand_ready_ = true;
        ++cand_readbacks;
        cand_readback_bytes += cand_host_.size() * 4;
        cand_readback_seconds += now() - t_c;
    }
    const int32_t * r = cand_host_.data() + (size_t) row * (1 + 2 * kCandCap);
    return r[0] < 0 ? nullptr : r;
}

void QwenGpu::read_logits(int row, float * dst) {
    if (row < 0 || row >= max_outputs_) throw std::out_of_range("read_logits: row");
    ck(cudaMemcpy(dst, d_logits_ + (size_t) row * c_.n_vocab, (size_t) c_.n_vocab * 4, cudaMemcpyDeviceToHost), "logits");
}

void QwenGpu::kv_check() const { kv_->check(); }
int QwenGpu::kv_pages_free() const { return kv_->pages_total() - kv_->pages_in_use() + kv_->pages_reclaimable(); }
bool QwenGpu::kv_step_fits(const std::vector<int> & slots, const std::vector<int> & new_positions) const { return kv_->step_fits(slots, new_positions); }
int QwenGpu::kv_room_for(const std::vector<int> & slots) const { return kv_->tiered() ? kv_->room_for(slots) : kv_pages_free(); }
bool QwenGpu::kv_tiered() const { return kv_->tiered(); }
const KvTierStats & QwenGpu::kv_tier() const { return kv_->tier_stats(); }
SlotTierStats QwenGpu::slot_tier(int slot) const {
    SlotTierStats t;
    const KvSlotStats & k = kv_->slot_stats(slot);
    t.kv_evictions = k.evictions; t.kv_restores = k.restores; t.kv_pages_to_host = k.pages_to_host; t.kv_pages_to_gpu = k.pages_to_gpu;
    t.state_evictions = slot_state_evictions_[(size_t) slot]; t.state_reloads = slot_state_reloads_[(size_t) slot];
    return t;
}
size_t QwenGpu::kv_host_bytes() const { return kv_->host_bytes(); }
size_t QwenGpu::kv_page_bytes() const { return kv_->page_bytes(); }

VramReport QwenGpu::vram() const {
    VramReport r;
    for (auto & L : layers_) {
        const MoeWeights & m = L.rec ? L.rw.moe : L.aw.moe;
        const size_t all = L.rec ? L.rw.bytes : L.aw.bytes;
        const size_t experts = m.up.bytes + m.gate.bytes + m.down.bytes;
        r.bytes["weights: expert matrices"] += experts;
        r.bytes["weights: router (float32)"] += (size_t) m.d * m.ne * 4;
        r.bytes["weights: other layer weights"] += all - experts - (size_t) m.d * m.ne * 4;
        if (L.ple) r.bytes["weights: other layer weights"] += L.pw.bytes;
    }
    r.bytes["weights: output projection and head mixer"] = out_.bytes + head_.down.bytes + head_.up.bytes;
    r.bytes[std::string("recurrent state, GPU buffers (") + (state_f16_ ? "float16" : "float32") + " matrices)"] = (size_t) n_bufs_ * state_bytes_;
    r.bytes["positional pages (K, V, indexer keys) + tables"] = kv_->bytes();
    r.bytes["compute workspace"] = ws_.bytes + aws_.bytes + io_bytes_;
    return r;
}

// ---- the model-independent kernels of this file for other models (cuda/step_kernels.h). Additions only: QwenGpu
// launches the kernels itself, as before.
void launch_take_rows(const float * d_src, const int * d_rows, int n_rows, int width, float * d_out) {
    k_take_rows<<<dim3((width + 255) / 256, n_rows), 256, 0, hs()>>>(d_src, d_rows, width, d_out);
}
void launch_argmax(const float * d_logits, int n_rows, int n_vocab, int * d_out) { k_argmax<<<n_rows, 1024, 0, hs()>>>(d_logits, n_vocab, d_out); }
void launch_candidates(const float * d_logits, int n_rows, int n_vocab, const int * d_argmax, int k, int cap, int * d_out) {
    k_candidates<<<n_rows, 1024, 0, hs()>>>(d_logits, n_vocab, d_argmax, k, cap, d_out);
}

} // namespace housho::native::cuda
