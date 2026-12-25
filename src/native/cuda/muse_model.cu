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
#include <sstream>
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
    if (const char * tw = getenv("HOUSHO_MUSE_TEST_WINDOW")) {
        // tests only: another window for the sliding layers (the values are then not the model's; ring and non-ring
        // still compute the same thing). Lets a short run cross the window many times.
        if (atoi(tw) > 0) {
            c_.sliding_window = atoi(tw);
            fprintf(stderr, "muse-glimmer: TEST WINDOW %d for the sliding layers: the values are NOT the model's\n", c_.sliding_window);
        }
    }
    int n_local = 0, n_global = 0;
    plane_.assign((size_t) c_.n_layer, 0);
    for (int l = 0; l < c_.n_layer; ++l) plane_[(size_t) l] = l;
    // HOUSHO_MUSE_KV_RING: 1 = separate pools for the full and the sliding layers (the sliding layers keep their window
    // only), 0 = one pool. Default 1 since the identity checks passed (65,536 positions at full depth, forks, snapshots,
    // eviction, cancel / resume, host tier under the scheduler); 0 when a disk tier is configured (the ring has none).
    const char * ring_s = getenv("HOUSHO_MUSE_KV_RING");
    const bool ring_env = ring_s && *ring_s ? atoi(ring_s) != 0 : o.kv_disk_pages <= 0;
    if (!(ring_s && *ring_s) && o.kv_disk_pages > 0) fprintf(stderr, "muse-glimmer: disk tier configured: one K/V pool (the ring has no disk tier)\n");
    for (int l = 0; l < c_.n_layer; ++l) (c_.sliding[(size_t) l] ? n_local : n_global)++;
    // HOUSHO_MUSE_KV_LO (default off): layers whose K / V rows get a second float16 plane (see muse_model.h)
    plane_lo_.assign((size_t) c_.n_layer, -1);
    const std::vector<char> lo_on = c_.kv_lo_layers();
    kv_i16_ = c_.kv_i16_layers();
    int n_i16 = 0;
    for (int l = 0; l < c_.n_layer; ++l) {
        n_i16 += kv_i16_[(size_t) l] ? 1 : 0;
        if (kv_i16_[(size_t) l] && lo_on[(size_t) l]) throw std::runtime_error("HOUSHO_MUSE_KV_I16 and HOUSHO_MUSE_KV_LO name the same layer");
    }
    if (n_i16 > 0) {
        if (getenv("HOUSHO_MUSE_KV_F32") && atoi(getenv("HOUSHO_MUSE_KV_F32"))) throw std::runtime_error("HOUSHO_MUSE_KV_I16 and HOUSHO_MUSE_KV_F32 exclude each other");
        idx_width_ = 2 * c_.n_head_kv;
        fprintf(stderr, "muse-glimmer: HOUSHO_MUSE_KV_I16=%s: K/V of %d layers as int16 with a float16 scale per position and head (Tensor-Core attention in these layers; default off)\n",
                getenv("HOUSHO_MUSE_KV_I16"), n_i16);
    }
    // HOUSHO_MUSE_KV_LO8 (default off): float16 rows + int8 residuals; two layers of a kind share one extra plane
    const std::vector<char> lo8_on = c_.kv_lo8_layers();
    int n8_local = 0, n8_global = 0, n_lo_f16 = 0, n_lo_f16_local = 0;
    for (int l = 0; l < c_.n_layer; ++l) {
        if (lo_on[(size_t) l]) ++n_lo_f16, n_lo_f16_local += c_.sliding[(size_t) l] ? 1 : 0;
        if (!lo8_on[(size_t) l]) continue;
        if (lo_on[(size_t) l] || kv_i16_[(size_t) l]) throw std::runtime_error("HOUSHO_MUSE_KV_LO8 names a layer of HOUSHO_MUSE_KV_LO or HOUSHO_MUSE_KV_I16");
        (c_.sliding[(size_t) l] ? n8_local : n8_global)++;
    }
    if (n8_local + n8_global > 0) {
        if (getenv("HOUSHO_MUSE_KV_F32") && atoi(getenv("HOUSHO_MUSE_KV_F32"))) throw std::runtime_error("HOUSHO_MUSE_KV_LO8 and HOUSHO_MUSE_KV_F32 exclude each other");
        idx_width_ = 2 * c_.n_head_kv;
        fprintf(stderr, "muse-glimmer: HOUSHO_MUSE_KV_LO8=%s: K/V of %d layers as float16 + int8 residual with a float16 scale per position and head (Tensor-Core attention in these layers; default off)\n",
                getenv("HOUSHO_MUSE_KV_LO8"), n8_local + n8_global);
    }
    // the k-th such layer of a kind: plane base + k / 2, half k % 2 (kv_i16_ = 2 + half)
    auto assign_lo8 = [&](int base_local, int base_global) {
        for (int l = 0, kl = 0, kg = 0; l < c_.n_layer; ++l) {
            if (!lo8_on[(size_t) l]) continue;
            int & k = c_.sliding[(size_t) l] ? kl : kg;
            plane_lo_[(size_t) l] = (c_.sliding[(size_t) l] ? base_local : base_global) + k / 2;
            kv_i16_[(size_t) l] = (char) (2 + k % 2);
            ++k;
        }
    };
    for (int l = 0; l < c_.n_layer; ++l)
        if (lo_on[(size_t) l]) (c_.sliding[(size_t) l] ? n_lo_local_ : n_lo_global_)++;
    n_lo_local_ += (n8_local + 1) / 2, n_lo_global_ += (n8_global + 1) / 2;      // from here on: extra PLANES per kind
    if (n_lo_f16 > 0)
        fprintf(stderr, "muse-glimmer: HOUSHO_MUSE_KV_LO=%s: K/V of %d layers as two float16 terms (Tensor-Core attention with both terms in these layers; default off)\n",
                getenv("HOUSHO_MUSE_KV_LO"), n_lo_f16);
    const int n_lo = n_lo_local_ + n_lo_global_;
    // kv_pages / kv_host_pages count pages of 64 positions of ALL planes (GpuModelTraits::kv_bytes_per_position has the
    // low-term planes): the ring's budget in plane-pages grows by the same factor.
    const double lo_scale = (double) (c_.n_layer + n_lo) / c_.n_layer;
    const int n_layers_kind_local = n_local, n_layers_kind_global = n_global;
    if (n_lo > 0 && getenv("HOUSHO_MUSE_KV_F32") && atoi(getenv("HOUSHO_MUSE_KV_F32"))) throw std::runtime_error("HOUSHO_MUSE_KV_LO and HOUSHO_MUSE_KV_F32 exclude each other");
    // Diagnosis only (default off): float32 K/V rows, as a pool of rows twice as wide (see muse_layer_forward); single pool only.
    kv_f32_ = getenv("HOUSHO_MUSE_KV_F32") && atoi(getenv("HOUSHO_MUSE_KV_F32"));
    if (kv_f32_) fprintf(stderr, "muse-glimmer: HOUSHO_MUSE_KV_F32=1: float32 K/V rows (DIAGNOSIS ONLY, twice the page size, reference attention kernel%s)\n", ring_env ? "; HOUSHO_MUSE_KV_RING ignored" : "");
    const bool ring = ring_env && !kv_f32_ && n_local > 0 && n_global > 0 && c_.sliding_window > 0;
    if (ring_env && !ring && !kv_f32_) fprintf(stderr, "muse-glimmer: HOUSHO_MUSE_KV_RING ignored: the model has no mix of sliding and full layers\n");
    muse_attn_ws_auto(std::min(128, o.n_slots), c_.n_head, o.max_positions);    // used only with HOUSHO_MUSE_ATTN_WS_MB=auto
    kv_debug_ = getenv("HOUSHO_MUSE_KV_CHECK") && atoi(getenv("HOUSHO_MUSE_KV_CHECK")) != 0;
    step_stats_ = getenv("HOUSHO_MUSE_STEP_STATS") ? atoi(getenv("HOUSHO_MUSE_STEP_STATS")) : 0;
    if (step_stats_ == 2 && (kv_debug_ || muse_prof_on())) throw std::runtime_error("HOUSHO_MUSE_STEP_STATS=2 (graph probe) cannot run with HOUSHO_MUSE_KV_CHECK or HOUSHO_MUSE_PROFILE");
    const bool poison = o.kv_poison || (getenv("HOUSHO_KV_POISON") && atoi(getenv("HOUSHO_KV_POISON")));
    auto stream = [&]() -> void * {
        if (o.kv_host_pages <= 0) return nullptr;
        cudaStream_t xs;
        ck(cudaStreamCreateWithFlags(&xs, cudaStreamNonBlocking), "stream");
        return xs;
    };
    const int page_len = 64;
    if (!ring) {
        xfer_ = stream();
        const int planes = c_.n_layer + n_lo, kv_pages = o.kv_pages, host_pages = o.kv_host_pages;
        for (int l = 0, a = c_.n_layer; l < c_.n_layer; ++l)
            if (lo_on[(size_t) l]) plane_lo_[(size_t) l] = a++;
        assign_lo8(c_.n_layer + n_lo_f16, c_.n_layer + n_lo_f16 + (n8_local + 1) / 2);
        kv_ = new KvManager(planes, c_.kv_dim() * (kv_f32_ ? 2 : 1), idx_width_, kv_pages, n_slots_, o.max_positions, page_len, host_pages, xfer_);
        if (o.kv_disk_pages > 0 && o.kv_host_pages > 0) kv_->enable_disk(o.kv_disk_path.c_str(), o.kv_disk_pages);
    } else {
        // per layer: plane in the pool of its kind
        for (int l = 0, a = 0, b = 0; l < c_.n_layer; ++l) plane_[(size_t) l] = c_.sliding[(size_t) l] ? a++ : b++;
        for (int l = 0, a = n_layers_kind_local, b = n_layers_kind_global; l < c_.n_layer; ++l)
            if (lo_on[(size_t) l]) plane_lo_[(size_t) l] = c_.sliding[(size_t) l] ? a++ : b++;
        // HOUSHO_MUSE_KV_LO8_RECENT = the sliding window (and not HOUSHO_MUSE_KV_LO8_RECENT_FULL=1, the study form
        // that stores every residual): the residual planes of the GLOBAL layers live in the ring of the sliding
        // layers, which holds exactly the positions the rule reads.
        const long recent = getenv("HOUSHO_MUSE_KV_LO8_RECENT") ? atol(getenv("HOUSHO_MUSE_KV_LO8_RECENT")) : 0;
        const bool full = getenv("HOUSHO_MUSE_KV_LO8_RECENT_FULL") && atoi(getenv("HOUSHO_MUSE_KV_LO8_RECENT_FULL"));
        const int g8 = (n8_global + 1) / 2;
        if (g8 > 0 && recent == c_.sliding_window && !full) {
            lo8_in_ring_ = true;
            n_lo_global_ -= g8, n_lo_local_ += g8;
            assign_lo8(n_layers_kind_local + n_lo_f16_local + g8, n_layers_kind_local + n_lo_f16_local);
            fprintf(stderr, "muse-glimmer: HOUSHO_MUSE_KV_LO8_RECENT=%ld = the sliding window: the K/V residuals of the %d global layers are stored in the ring pool (%d planes)\n", recent, n8_global, g8);
        } else
            assign_lo8(n_layers_kind_local + n_lo_f16_local, n_layers_kind_global + (n_lo_f16 - n_lo_f16_local));
        // from here on n_local / n_global count the PLANES of the two pools (the byte budget below is in plane-pages)
        n_local += n_lo_local_, n_global += n_lo_global_;
        // The budget, in plane-pages (a page of the single pool is n_layer of them): split so that the number of
        // sequences of `ref` positions is largest. Between steps a sequence holds at most lps = ceil((window - 1) / 64) + 1
        // local pages and ceil(ref / page_len) global pages; a step adds at most ceil(max_tokens / 64) pages plus one per
        // sequence in it (a new or privately copied last page) before its trims: that headroom is set aside once.
        const int max_pages_seq = (o.max_positions + page_len - 1) / page_len;
        const int lps = std::min(max_pages_seq, (c_.sliding_window - 1 + page_len - 1) / page_len + 1);
        const long headroom = (max_tokens_ + page_len - 1) / page_len + std::min(n_slots_, max_tokens_);
        auto env_int = [](const char * n) { const char * v = getenv(n); return v ? atol(v) : 0L; };
        const long ref = env_int("HOUSHO_MUSE_KV_REF_CTX") > 0 ? env_int("HOUSHO_MUSE_KV_REF_CTX") : o.max_positions;
        const double gps = (double) ((ref + page_len - 1) / page_len);
        auto split = [&](long pages, long * local, long * global) {
            const double budget = (double) pages * c_.n_layer * lo_scale;
            const double n_seq = std::max(0.0, budget - (double) headroom * n_local) / ((double) n_local * lps + (double) n_global * gps);
            long L = std::min((long) (n_seq * lps), (long) n_slots_ * lps) + headroom;
            L = std::max(1L, std::min(L, (long) ((budget - n_global) / n_local)));
            long G = std::max(1L, (long) ((budget - (double) L * n_local) / n_global));
            G = std::min(G, (long) n_slots_ * max_pages_seq + n_slots_);       // more could never be referenced
            *local = L, *global = G;
        };
        long L = 0, G = 0, hL = 0, hG = 0, dL = 0, dG = 0;
        split(o.kv_pages, &L, &G);
        if (env_int("HOUSHO_MUSE_KV_LOCAL_PAGES") > 0) L = env_int("HOUSHO_MUSE_KV_LOCAL_PAGES");
        if (env_int("HOUSHO_MUSE_KV_GLOBAL_PAGES") > 0) G = env_int("HOUSHO_MUSE_KV_GLOBAL_PAGES");
        if (o.kv_host_pages > 0) {
            // the host and file tiers in the proportion of the device pools
            const double fl = (double) L * n_local / ((double) L * n_local + (double) G * n_global);
            hL = std::max(1L, (long) ((double) o.kv_host_pages * c_.n_layer * lo_scale * fl / n_local));
            hG = std::max(1L, (long) ((double) o.kv_host_pages * c_.n_layer * lo_scale * (1 - fl) / n_global));
            if (env_int("HOUSHO_MUSE_KV_LOCAL_HOST_PAGES") > 0) hL = env_int("HOUSHO_MUSE_KV_LOCAL_HOST_PAGES");
            if (env_int("HOUSHO_MUSE_KV_GLOBAL_HOST_PAGES") > 0) hG = env_int("HOUSHO_MUSE_KV_GLOBAL_HOST_PAGES");
            if (o.kv_disk_pages > 0) {
                dL = std::max(1L, (long) ((double) o.kv_disk_pages * c_.n_layer * lo_scale * fl / n_local));
                dG = std::max(1L, (long) ((double) o.kv_disk_pages * c_.n_layer * lo_scale * (1 - fl) / n_global));
            }
        }
        // With a local pool that holds the window of every slot plus the headroom of a step, only the global pool can
        // run out: kv_pages_free() then counts its pages alone.
        local_covers_all_ = L >= (long) n_slots_ * lps + headroom;
        xfer_ = stream(), xfer_l_ = stream();       // one transfer stream per pool: each manager orders its own copies
        kv_ = new KvManager(n_global, c_.kv_dim(), idx_width_, (int) G, n_slots_, o.max_positions, page_len, (int) hG, xfer_);
        kvl_ = new KvManager(n_local, c_.kv_dim(), idx_width_, (int) L, n_slots_, o.max_positions, page_len, (int) hL, xfer_l_);
        kv_->set_strict_table(true);
        kvl_->set_window(c_.sliding_window);
        if (const char * fault = getenv("HOUSHO_MUSE_KV_FAULT")) {
            // Negative controls of the validation (tests only; the engine is then WRONG on purpose): the local pool
            // trims two pages too early while the kernels keep the model's window.
            //   early   the trimmed page-table entries are -1: HOUSHO_MUSE_KV_CHECK must refuse the step
            //   stale   the trimmed entries keep pointing at the freed pages: poison (NaN) or the comparison must show it
            const std::string f = fault;
            if (f == "early" || f == "stale") {
                fprintf(stderr, "muse-glimmer: FAULT INJECTION '%s': local pages are freed while still in the window\n", fault);
                kvl_->set_window(std::max(1, c_.sliding_window - 2 * page_len));
                if (f == "stale") kvl_->set_strict_table(false);
            }
        }
        if (dG > 0) kv_->enable_disk(o.kv_disk_path.c_str(), (int) dG);
        if (dL > 0) kvl_->enable_disk((o.kv_disk_path + ".local").c_str(), (int) dL);
        if (getenv("HOUSHO_LOAD_VERBOSE") || getenv("HOUSHO_MUSE_KV_VERBOSE"))
            fprintf(stderr, "muse-glimmer: KV ring on: global pool %ld pages x %d planes, local pool %ld pages x %d planes (window %d, at most %d local pages per sequence between steps); host pages %ld / %ld\n",
                    G, n_global, L, n_local, c_.sliding_window, lps, hG, hL);
    }
    for (KvManager * k : {kv_, kvl_}) {
        if (!k || !poison) continue;
        k->set_poison(true);
        k->set_poison_on_free(true);
    }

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
    if (kv_debug_) fprintf(stderr, "muse kv check, at the end: %s\n", kv_pools_json().c_str());
    if (step_stats_) step_stats_print();
    delete kv_;
    delete kvl_;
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
    if (xfer_l_) cudaStreamDestroy((cudaStream_t) xfer_l_);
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
    if (!kv_->step_fits(run_slot, run_len) || (kvl_ && !kvl_->step_fits(run_slot, run_len))) throw std::runtime_error("kv pool: the step does not fit (its sequences and new positions need more pages than the pool can free)");
    // embedding rows as stored, from the mapped file
    const GTensor & te = g_.get("token_embd.weight");
    for (int i = 0; i < T; ++i) memcpy(h_embd_ + (size_t) i * embd_row_, te.data + (size_t) tokens[(size_t) i] * embd_row_, embd_row_);
    io_.host_prep_s += since(t_begin);
    io_.h2d_input_bytes += (size_t) T * (embd_row_ + 8) + (n_out > 0 && n_out != T ? (size_t) n_out * 4 : 0);
    for (KvManager * k : {kv_, kvl_}) {
        if (!k) continue;
        k->begin_step(run_slot);                                  // none of the step's sequences can be a victim from here on
        for (int i = 0; i < R; ++i) k->use(run_slot[(size_t) i]); // their pages: on the GPU, transfers awaited
        for (int i = 0; i < T; ++i) k->append(slots[(size_t) i]); // the rows of the new positions are writable; page tables are current
    }
    // The pinned staging buffer is not reused before the readback at the end of the step.
    const double prep_before = io_.host_prep_s;
    const bool probe = step_stats_ == 2;
    const auto t_cap = std::chrono::steady_clock::now();
    if (probe) ck(cudaStreamBeginCapture(hs(), cudaStreamCaptureModeThreadLocal), "graph probe: begin capture");
    muse_prof_mark(-1);
    ck(cudaMemcpyAsync(d_embd_raw_, h_embd_, (size_t) T * embd_row_, cudaMemcpyHostToDevice, hs()), "upload");
    ck(cudaMemcpyAsync(d_slots_, slots.data(), (size_t) T * 4, cudaMemcpyHostToDevice, hs()), "upload");
    ck(cudaMemcpyAsync(d_pos_, pos.data(), (size_t) T * 4, cudaMemcpyHostToDevice, hs()), "upload");
    if (n_out > 0 && n_out != T) ck(cudaMemcpyAsync(d_want_, out_rows.data(), (size_t) n_out * 4, cudaMemcpyHostToDevice, hs()), "upload");
    muse_attn_step(*std::max_element(pos.begin(), pos.end()));      // lets the fast attention size its use of the score workspace
    if (kv_debug_) {
        // every page-table entry the step will read must be a page its sequence holds (a trimmed entry is -1)
        long rd[2] = {0, 0}, held[2] = {0, 0};
        const long bad_g = muse_kv_table_check(kv_->dev(), kv_->pages_total(), d_slots_, d_pos_, T, 0, &rd[0], &held[0]);
        const long bad_l = kvl_ ? muse_kv_table_check(kvl_->dev(), kvl_->pages_total(), d_slots_, d_pos_, T, c_.sliding_window, &rd[1], &held[1]) : 0;
        ++chk_steps_;
        for (int i = 0; i < 2; ++i) chk_read_[i] = std::max(chk_read_[i], rd[i]), chk_held_[i] = std::max(chk_held_[i], held[i]);
        // a row of a sliding layer reads the pages that overlap its window, never more: (window + page - 2) / page + 1
        if (kvl_ && rd[1] > (c_.sliding_window + 62) / 64 + 1)
            throw std::logic_error("muse kv check: a row would read " + std::to_string(rd[1]) + " local pages, more than its window overlaps");
        if (bad_g || bad_l)
            throw std::logic_error("muse kv check: the step would read " + std::to_string(bad_g) + " global and " + std::to_string(bad_l) + " local page-table entries that are not held pages");
    }
    q4k_decode_rows(d_embd_raw_, T, d, ws_.h);
    muse_embed_norm(c_, ws_.h, T, d_x_);
    muse_prof_mark(kProfEmbed);
    if (trace_) trace_->assign(layers_.size(), {});
    ws_.h_ready = false;
    KvPoolDev kvl_dev;
    if (kvl_) kvl_dev = kvl_->dev();
    for (size_t l = 0; l < layers_.size(); ++l) {
        muse_layer_forward(layers_[l], c_, ws_, kvl_ && layers_[l].sliding ? kvl_->dev() : kv_->dev(), d_slots_, d_pos_, d_x_, T, l + 1 < layers_.size() ? &layers_[l + 1] : nullptr, diag_,
                           plane_[(size_t) layers_[l].index], plane_lo_[(size_t) layers_[l].index], (int) kv_i16_[(size_t) layers_[l].index],
                           lo8_in_ring_ && !layers_[l].sliding && kv_i16_[(size_t) layers_[l].index] >= 2 ? &kvl_dev : nullptr);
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
    StepAcc * acc = nullptr;
    if (step_stats_) {
        // kind of step: a run of one row is a decoding row (a prompt's last single token counts as one too)
        int n_dec = 0;
        double ps = 0;
        for (int i = 0; i < R; ++i) n_dec += run_len[(size_t) i] == 1;
        for (int i = 0; i < T; ++i) ps += pos[(size_t) i];
        const int kind = n_dec == R ? 0 : n_dec == 0 ? 2 : 1;
        const int rb = T <= 1 ? 0 : T <= 8 ? 1 : T <= 32 ? 2 : T <= 128 ? 3 : T <= 512 ? 4 : 5;
        const double pm = ps / T;
        const int pb = pm < 2048 ? 0 : pm < 8192 ? 1 : pm < 16384 ? 2 : pm < 32768 ? 3 : 4;
        acc = &step_acc_[kind * 100 + rb * 10 + pb];
        acc->steps++, acc->rows += T, acc->decode_rows += n_dec, acc->prompt_rows += T - n_dec, acc->pos_sum += ps;
    }
    if (probe) {
        // every launch of the step is in the capture; count its nodes, then run it once as a graph
        cudaGraph_t g = nullptr;
        ck(cudaStreamEndCapture(hs(), &g), "graph probe: end capture");
        const auto t1 = std::chrono::steady_clock::now();
        size_t nn = 0;
        ck(cudaGraphGetNodes(g, nullptr, &nn), "graph probe: nodes");
        std::vector<cudaGraphNode_t> nodes(nn);
        if (nn) ck(cudaGraphGetNodes(g, nodes.data(), &nn), "graph probe: nodes");
        for (size_t i = 0; i < nn; ++i) {
            cudaGraphNodeType ty;
            ck(cudaGraphNodeGetType(nodes[i], &ty), "graph probe: node type");
            if (ty == cudaGraphNodeTypeKernel) acc->g_kernels++;
            else if (ty == cudaGraphNodeTypeMemcpy) acc->g_memcpys++;
            else if (ty == cudaGraphNodeTypeMemset) acc->g_memsets++;
            else acc->g_other++;
        }
        const auto t2 = std::chrono::steady_clock::now();
        cudaGraphExec_t ex = nullptr;
        ck(cudaGraphInstantiate(&ex, g, 0), "graph probe: instantiate");
        const auto t3 = std::chrono::steady_clock::now();
        ck(cudaGraphLaunch(ex, hs()), "graph probe: launch");
        const auto t4 = std::chrono::steady_clock::now();
        ck(cudaStreamSynchronize(hs()), "graph probe: synchronize");
        const auto t5 = std::chrono::steady_clock::now();
        auto sec = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) { return std::chrono::duration<double>(b - a).count(); };
        acc->g_capture_s += sec(t_cap, t1), acc->g_inst_s += sec(t2, t3), acc->g_launch_s += sec(t3, t4), acc->g_exec_s += sec(t3, t5);
        cudaGraphExecDestroy(ex), cudaGraphDestroy(g);
    }
    // Ring: every kernel of the step is enqueued. The stepped sequences drop their references to the local pages that
    // are now wholly out of their window; a page nobody else references is freed behind these kernels (kv.h).
    if (kvl_)
        for (int i = 0; i < R; ++i) kvl_->trim(run_slot[(size_t) i]);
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
    if (acc) {
        double before[kMuseProfN];
        std::copy(muse_prof_ms(), muse_prof_ms() + kMuseProfN, before);
        muse_prof_step_end();
        for (int i = 0; i < kMuseProfN; ++i) acc->prof_ms[i] += muse_prof_ms()[i] - before[i];
        acc->enq_s += std::chrono::duration<double>(t_read - t_begin).count(), acc->prep_s += io_.host_prep_s - prep_before, acc->wait_s += since(t_read);
        if ((++ss_tick_ & 255) == 1) {                           // a copy other threads may read (/v1/stats)
            std::string j = step_stats_build();
            std::lock_guard<std::mutex> lk(ss_mu_);
            ss_json_.swap(j);
        }
    } else {
        muse_prof_step_end();
    }
    if (logits) {
        logits->resize((size_t) n_out * c_.n_vocab);
        if (n_out) ck(cudaMemcpy(logits->data(), d_logits_, logits->size() * 4, cudaMemcpyDeviceToHost), "logits");
    }
    for (int i = 0; i < T; ++i) ++pos_[(size_t) slots[(size_t) i]];
}

std::string MuseGpu::step_stats_build() const {
    std::string out;
    static const char * const kinds[] = {"decode", "mixed", "prefill"};
    static const char * const rbs[] = {"1", "2-8", "9-32", "33-128", "129-512", "513+"};
    static const char * const pbs[] = {"<2048", "<8192", "<16384", "<32768", ">=32768"};
    for (const auto & kv : step_acc_) {
        const StepAcc & a = kv.second;
        const double n = (double) a.steps;
        std::string prof;
        for (int i = 0; i < kMuseProfN; ++i) {
            if (a.prof_ms[i] <= 0) continue;
            char b[96];
            snprintf(b, sizeof b, "%s\"%s\":%.4f", prof.empty() ? "" : ",", muse_prof_name(i), a.prof_ms[i] / n);
            prof += b;
        }
        char line[4096];
        snprintf(line, sizeof line, "{\"kind\":\"%s\",\"rows\":\"%s\",\"pos\":\"%s\",\"steps\":%ld,\"rows_total\":%ld,\"prompt_rows\":%ld,\"decode_rows\":%ld,\"rows_mean\":%.2f,"
                "\"pos_mean\":%.0f,\"host_enqueue_ms\":%.4f,\"host_prep_ms\":%.4f,\"wait_ms\":%.4f,\"step_ms\":%.4f,\"prof_ms\":{%s},"
                "\"graph\":{\"kernels\":%.1f,\"memcpys\":%.1f,\"memsets\":%.1f,\"other\":%.1f,\"capture_ms\":%.4f,\"instantiate_ms\":%.4f,\"launch_ms\":%.4f,\"launch_to_done_ms\":%.4f}}",
                kinds[kv.first / 100], rbs[kv.first / 10 % 10], pbs[kv.first % 10], a.steps, a.rows, a.prompt_rows, a.decode_rows, (double) a.rows / n, a.pos_sum / (double) std::max(1L, a.rows),
                a.enq_s * 1e3 / n, a.prep_s * 1e3 / n, a.wait_s * 1e3 / n, (a.enq_s + a.wait_s) * 1e3 / n, prof.c_str(),
                (double) a.g_kernels / n, (double) a.g_memcpys / n, (double) a.g_memsets / n, (double) a.g_other / n, a.g_capture_s * 1e3 / n, a.g_inst_s * 1e3 / n, a.g_launch_s * 1e3 / n, a.g_exec_s * 1e3 / n);
        out += out.empty() ? "[" : ",\n";
        out += line;
    }
    return out.empty() ? "" : out + "]";
}

void MuseGpu::step_stats_print() const {
    const std::string j = step_stats_build();
    if (j.empty()) return;
    size_t at = 1;                                              // one object per line
    while (at < j.size()) {
        size_t e = j.find(",\n", at);
        if (e == std::string::npos) e = j.size() - 1;
        fprintf(stderr, "MUSE_STEP_STATS %s\n", j.substr(at, e - at).c_str());
        at = e + 2;
    }
}

std::string MuseGpu::step_stats_json() const {
    std::lock_guard<std::mutex> lk(ss_mu_);
    return ss_json_;
}

void MuseGpu::fork(int src, int dst) {
    if (pos_[(size_t) dst] != 0) throw std::logic_error("fork: destination slot is in use");
    kv_->fork(src, dst);        // page table only; a shared last page is copied by the side that appends to it first
    if (kvl_) kvl_->fork(src, dst);     // the local pages src still holds (its window), with src's trim point
    pos_[(size_t) dst] = pos_[(size_t) src];
}

void MuseGpu::release(int slot) {
    kv_->release(slot);
    if (kvl_) kvl_->release(slot);
    pos_[(size_t) slot] = 0;
}

void MuseGpu::evict(int slot) {                 // a no-op without the host tier
    kv_->evict(slot);
    if (kvl_) kvl_->evict(slot);
}
void MuseGpu::prefetch(int slot) {              // only into free pages; all or nothing per pool
    if (kv_->restore(slot, false) && kvl_) kvl_->restore(slot, false);
}
bool MuseGpu::prefetch_if_free(int slot) {
    if (!kv_->restore_if_free(slot)) return false;
    return !kvl_ || kvl_->restore_if_free(slot);
}
void MuseGpu::kv_privatize(int slot) {
    kv_->privatize(slot);
    if (kvl_) kvl_->privatize(slot);
}
void MuseGpu::kv_check() const {
    kv_->check();
    if (!kvl_) return;
    kvl_->check();
    for (int s = 0; s < n_slots_; ++s)
        if (kv_->length(s) != pos_[(size_t) s] || kvl_->length(s) != pos_[(size_t) s]) throw std::logic_error("muse kv check: slot " + std::to_string(s) + " has different lengths in the two pools");
}
int MuseGpu::kv_pages_free() const {
    const int g = kv_->pages_total() - kv_->pages_in_use() + kv_->pages_reclaimable();
    if (!kvl_) return g;
    // Pages of 64 positions that can still be appended. A sequence needs a page of the global pool for every 64
    // positions and of the local pool only for its window: when the local pool was sized for the window of every slot
    // (plus a step's headroom) it cannot be what runs out, and without a host tier the global count is the answer.
    // Otherwise (a small budget, explicit pool sizes, or a host tier that lets more sequences exist than fit the
    // GPU): the smaller of the two, which is what a new or short sequence can take.
    const int l = kvl_->pages_total() - kvl_->pages_in_use() + kvl_->pages_reclaimable();
    if (local_covers_all_ && !kvl_->tiered()) return g;
    return std::min(g, l);
}
bool MuseGpu::kv_step_fits(const std::vector<int> & slots, const std::vector<int> & new_positions) const {
    return kv_->step_fits(slots, new_positions) && (!kvl_ || kvl_->step_fits(slots, new_positions));
}
bool MuseGpu::kv_tiered() const { return kv_->tiered(); }
const KvTierStats & MuseGpu::kv_tier() const {
    if (!kvl_) return kv_->tier_stats();
    const KvTierStats & a = kv_->tier_stats(), & b = kvl_->tier_stats();
    KvTierStats & t = tier_sum_;
    t.evictions = a.evictions + b.evictions, t.restores = a.restores + b.restores;
    t.pages_to_host = a.pages_to_host + b.pages_to_host, t.pages_to_gpu = a.pages_to_gpu + b.pages_to_gpu;
    t.pages_dropped = a.pages_dropped + b.pages_dropped, t.pages_kept = a.pages_kept + b.pages_kept, t.pages_hit = a.pages_hit + b.pages_hit;
    t.auto_evictions = a.auto_evictions + b.auto_evictions;
    t.bytes_to_host = a.bytes_to_host + b.bytes_to_host, t.bytes_to_gpu = a.bytes_to_gpu + b.bytes_to_gpu;
    t.host_pages_in_use = a.host_pages_in_use + b.host_pages_in_use;
    t.xfer_s = a.xfer_s + b.xfer_s, t.stall_s = a.stall_s + b.stall_s, t.host_wait_s = a.host_wait_s + b.host_wait_s;
    t.xfer_batches = a.xfer_batches + b.xfer_batches, t.stalls = a.stalls + b.stalls, t.host_waits = a.host_waits + b.host_waits;
    t.pages_to_disk = a.pages_to_disk + b.pages_to_disk, t.pages_from_disk = a.pages_from_disk + b.pages_from_disk, t.host_copies_dropped = a.host_copies_dropped + b.host_copies_dropped;
    t.bytes_to_disk = a.bytes_to_disk + b.bytes_to_disk, t.bytes_from_disk = a.bytes_from_disk + b.bytes_from_disk;
    t.disk_write_s = a.disk_write_s + b.disk_write_s, t.disk_read_s = a.disk_read_s + b.disk_read_s;
    t.disk_pages_in_use = a.disk_pages_in_use + b.disk_pages_in_use;
    return t;       // page counts are pages of either pool (different sizes); the byte counts are exact
}
size_t MuseGpu::kv_host_bytes() const { return kv_->host_bytes() + (kvl_ ? kvl_->host_bytes() : 0); }
size_t MuseGpu::kv_page_bytes() const { return kv_->page_bytes() + (kvl_ ? kvl_->page_bytes() : 0); }      // 64 positions, all layers

void MuseGpu::kv_save(int slot, const std::string & path) const {
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("kv_save: cannot write " + path);
    const int head[2] = {kvl_ ? 2 : 1, pos_[(size_t) slot]};
    fwrite(head, sizeof(head), 1, f);
    try {
        kv_->save_slot(slot, f);
        if (kvl_) kvl_->save_slot(slot, f);
    } catch (...) {
        fclose(f);
        throw;
    }
    if (fclose(f) != 0) throw std::runtime_error("kv_save: write failed");
}

void MuseGpu::kv_load(int slot, const std::string & path) {
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("kv_load: cannot read " + path);
    int head[2] = {0, 0};
    try {
        if (fread(head, sizeof(head), 1, f) != 1 || head[0] != (kvl_ ? 2 : 1)) throw std::runtime_error("kv_load: the file was saved with another ring setting");
        if (pos_[(size_t) slot] != 0) throw std::logic_error("kv_load: the slot is in use");
        kv_->load_slot(slot, f);
        if (kvl_) kvl_->load_slot(slot, f);
    } catch (...) {
        fclose(f);
        throw;
    }
    fclose(f);
    pos_[(size_t) slot] = head[1];
}

MuseKvUsage MuseGpu::kv_usage() const {
    MuseKvUsage u;
    u.ring = kvl_ != nullptr, u.window = c_.sliding_window;
    const KvManager * k[2] = {kv_, kvl_};
    for (int i = 0; i < 2; ++i) {
        if (!k[i]) continue;
        u.page_bytes[i] = k[i]->page_bytes(), u.pages_total[i] = k[i]->pages_total(), u.pages_free[i] = k[i]->pages_free(), u.pages_pending[i] = k[i]->pages_pending();
        u.pages_referenced[i] = k[i]->pages_referenced(), u.copies_on_write[i] = k[i]->copies_on_write();
        u.pages_shared[i] = k[i]->pages_shared_total(), u.refs[i] = k[i]->refs_total(), u.tier[i] = k[i]->tier_stats();
        u.read_pages_max[i] = chk_read_[i], u.held_pages_max[i] = chk_held_[i];
    }
    u.check_steps = chk_steps_;
    if (kvl_) {
        u.trim_refs_dropped = kvl_->trim_refs_dropped(), u.trim_pages_freed = kvl_->trim_pages_freed();
        u.trim_pages_reused = kvl_->trim_pages_reused(), u.trim_pages_reused_by_other = kvl_->trim_pages_reused_by_other();
    }
    return u;
}
int MuseGpu::kv_slot_pages(int slot, int pool) const { return pool == 0 ? kv_->slot_pages(slot) : kvl_ ? kvl_->slot_pages(slot) : 0; }
size_t MuseGpu::kv_slot_bytes(int slot) const {
    return (size_t) kv_->slot_pages(slot) * kv_->page_bytes() + (kvl_ ? (size_t) kvl_->slot_pages(slot) * kvl_->page_bytes() : 0);
}

std::string MuseGpu::kv_pools_json() const {
    // One object per pool (with the ring off there is one pool, "global", holding every layer). Bytes are GPU + host.
    const MuseKvUsage u = kv_usage();
    int n_local = 0;
    for (size_t l = 0; l < layers_.size(); ++l) n_local += layers_[l].sliding ? 1 : 0;
    const int planes[2] = {(kvl_ ? (int) layers_.size() - n_local + n_lo_global_ : (int) layers_.size() + n_lo_local_ + n_lo_global_), kvl_ ? n_local + n_lo_local_ : 0};
    std::string s = "{\"ring\":" + std::string(kvl_ ? "true" : "false") + ",\"window\":" + std::to_string(u.window) + ",\"check_steps\":" + std::to_string(u.check_steps);
    const char * name[2] = {"global", "local"};
    for (int i = 0; i < (kvl_ ? 2 : 1); ++i) {
        const KvTierStats & t = u.tier[i];
        const int in_use = u.pages_total[i] - u.pages_free[i] - u.pages_pending[i];
        const size_t row_layer = planes[i] > 0 ? u.page_bytes[i] / (size_t) planes[i] : 0;      // bytes of one page of one layer
        char b[1400];
        snprintf(b, sizeof b, ",\"%s\":{\"layers\":%d,\"page_bytes\":%zu,\"pages_total\":%d,\"pages_free\":%d,\"pages_pending\":%d,\"gpu_pages_in_use\":%d,\"gpu_bytes_in_use\":%zu,"
                 "\"pages_referenced\":%d,\"pages_shared\":%d,\"pages_private\":%d,\"references\":%ld,\"bytes_saved_by_sharing\":%zu,\"copies_on_write\":%ld,"
                 "\"evictions\":%ld,\"restores\":%ld,\"auto_evictions\":%ld,\"pages_to_host\":%ld,\"pages_to_gpu\":%ld,\"bytes_to_host\":%zu,\"bytes_to_gpu\":%zu,\"host_pages_in_use\":%d,"
                 "\"xfer_s\":%.6f,\"stall_s\":%.6f,\"host_wait_s\":%.6f,"
                 "\"check_read_pages_max_per_row_layer\":%ld,\"check_read_bytes_max_per_row_layer\":%zu,\"check_held_pages_max_per_sequence\":%ld",
                 name[i], planes[i], u.page_bytes[i], u.pages_total[i], u.pages_free[i], u.pages_pending[i], in_use, (size_t) in_use * u.page_bytes[i], u.pages_referenced[i], u.pages_shared[i],
                 u.pages_referenced[i] - u.pages_shared[i], u.refs[i], (size_t) (u.refs[i] - u.pages_referenced[i]) * u.page_bytes[i], u.copies_on_write[i], t.evictions, t.restores,
                 t.auto_evictions, t.pages_to_host, t.pages_to_gpu, t.bytes_to_host, t.bytes_to_gpu, t.host_pages_in_use, t.xfer_s, t.stall_s, t.host_wait_s, u.read_pages_max[i],
                 (size_t) u.read_pages_max[i] * row_layer, u.held_pages_max[i]);
        s += b;
        if (i == 1) {
            snprintf(b, sizeof b, ",\"read_bound_pages_per_row_layer\":%d,\"trim_pages_freed\":%ld,\"trim_pages_reused\":%ld,\"trim_pages_reused_by_other\":%ld",
                     (u.window + 62) / 64 + 1, u.trim_pages_freed, u.trim_pages_reused, u.trim_pages_reused_by_other);
            s += b;
        }
        s += "}";
    }
    return s + "}";
}

SlotTierStats MuseGpu::slot_tier(int slot) const {
    SlotTierStats t;
    const KvSlotStats & k = kv_->slot_stats(slot);
    t.kv_evictions = k.evictions, t.kv_restores = k.restores, t.kv_pages_to_host = k.pages_to_host, t.kv_pages_to_gpu = k.pages_to_gpu;
    if (kvl_) {     // evictions and restores of the sequence are counted once (both pools move together); pages of both
        const KvSlotStats & l = kvl_->slot_stats(slot);
        t.kv_pages_to_host += l.pages_to_host, t.kv_pages_to_gpu += l.pages_to_gpu;
    }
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
    if (kvl_) {
        r.bytes["positional pages, full layers (K, V float16) + tables"] = kv_->bytes();
        r.bytes["positional pages, sliding layers: window pool (K, V float16) + tables"] = kvl_->bytes();
    } else {
        r.bytes[kv_f32_ ? "positional pages (K, V float32: DIAGNOSIS) + tables" : "positional pages (K, V float16) + tables"] = kv_->bytes();
    }
    r.bytes["compute workspace"] = ws_.bytes + io_bytes_;
    return r;
}

} // namespace housho::native::cuda
