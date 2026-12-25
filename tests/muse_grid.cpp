// Muse Glimmer on the GPU: synthetic whole-model speed grid (no scheduler, no sampling; greedy argmax fed back).
//
//   muse_grid <model.gguf> <ids.txt> [--mode decode|prefill|sustain] [--kind forks|distinct] [--ctx a,b,..]
//             [--seqs a,b,..] [--kv-gib G] [--steps N] [--chunks a,b,..] [--at a,b,..] [--seconds S]
//
//   decode   cells sequences x context. One base sequence is evaluated to the context, then n sequences are made
//            from it:
//              forks     page tables only: all n read the SAME physical K/V pages (only the page a fork appends to
//                        becomes private)
//              distinct  forks made private (GpuModel::kv_privatize): every sequence has its own physical copy of
//                        every page, as n unrelated sequences of that length would; the contents are equal, which
//                        does not change what the kernels do
//            A cell whose K/V does not fit the pool (--kv-gib) is listed as excluded and not run.
//   prefill  2,048 new positions in chunks of C rows on top of a sequence that holds P positions, one output per
//            chunk; per chunk size and P.
//   sustain  --seqs (one value) distinct sequences from a 2,048-position context decode without pause for --seconds;
//            a line per 30 s with tokens/s, temperature and clock.
// Every line carries the component times (stream events, see muse_prof_*), nvidia-smi before -> after, and whether the
// clock was below 1,400 MHz (throttled). ids.txt: token ids of a text (cycled; BOS once).
#include "housho/native/cuda/muse_attn.h"
#include "housho/native/cuda/muse_model.h"
#include "housho/native/gguf.h"
#include "muse_test_util.h"
#include <cmath>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace housho::native;
using namespace housho::native::cuda;

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static std::string smi() {
    FILE * p = popen("nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader 2>/dev/null", "r");
    if (!p) return "?";
    char b[160] = {0};
    if (!fgets(b, sizeof b, p)) b[0] = 0;
    pclose(p);
    std::string s = b;
    while (!s.empty() && (s.back() == '\n' || s.back() == ' ')) s.pop_back();
    return s;
}
static int smi_temp(const std::string & s) { return atoi(s.c_str()); }
static int smi_clock(const std::string & s) {
    const size_t c = s.find(',');
    return c == std::string::npos ? 0 : atoi(s.c_str() + c + 1);
}

static std::vector<int> list(const std::string & s) {
    std::vector<int> v;
    std::stringstream ss(s);
    std::string x;
    while (std::getline(ss, x, ',')) v.push_back(atoi(x.c_str()));
    return v;
}

static void cool(int limit, int max_s = 600) {
    const double t0 = now();
    while (smi_temp(smi()) > limit && now() - t0 < max_s) std::this_thread::sleep_for(std::chrono::seconds(5));
    printf("  (GPU %s after waiting %.0f s for <= %d C)\n", smi().c_str(), now() - t0, limit);
}

// one result line: wall per step, tokens/s, the components of the profiled steps, GPU before -> after
static void line(const char * what, double wall_ms, double tokens, const std::string & before, const std::string & after) {
    const double * ms = muse_prof_ms();
    const long steps = std::max(1L, muse_prof_steps());
    auto v = [&](std::initializer_list<int> c) {
        double x = 0;
        for (int i : c) x += ms[i];
        return x / steps;
    };
    double gpu_ms = 0;
    for (int i = 0; i < kMuseProfN; ++i) gpu_ms += ms[i] / steps;
    const int clk = std::min(smi_clock(before), smi_clock(after));
    printf("%-40s wall %9.2f ms = %8.1f tok/s | linears %8.2f  attn global %8.2f  attn local %8.2f  Q norm(+RoPE) g %6.2f l %6.2f  K norm(+RoPE)+KV write g %6.2f l %6.2f  "
           "RMSNorm %6.2f  f16 prep %6.2f  SiLU %6.2f  embed %5.2f  head+argmax %6.2f  host/launch/sync %6.2f | %s -> %s | %s\n",
           what, wall_ms, tokens / wall_ms * 1000, v({kProfQ, kProfKV, kProfGate, kProfO, kProfFfnGate, kProfFfnUp, kProfFfnDown}), v({kProfAttn}), v({kProfAttnLocal}), v({kProfQkPrep}),
           v({kProfQPrepLocal}), v({kProfKPrep}), v({kProfKPrepLocal}), v({kProfNorm}), v({kProfPrep}), v({kProfSilu}), v({kProfEmbed}), v({kProfHead, kProfArgmax}), wall_ms - gpu_ms,
           before.c_str(), after.c_str(), clk < 1400 ? "THROTTLED" : "full clock");
    fflush(stdout);
}

int main(int argc, char ** argv) {
    if (argc < 3) return 2;
    setvbuf(stdout, nullptr, _IOLBF, 0);
    std::string mode = "decode", kind = "forks";
    std::vector<int> ctxs = {2048, 8192, 32768, 65536}, seqs = {1, 8, 16, 32, 64, 128}, chunks = {256, 512, 1024, 2048}, ats = {0, 8192, 32768};
    double kv_gib = 56, seconds = 330;
    int steps = 5;
    for (int a = 3; a < argc; ++a) {
        const std::string s = argv[a];
        auto val = [&] { return a + 1 < argc ? argv[++a] : ""; };
        if (s == "--mode") mode = val();
        else if (s == "--kind") kind = val();
        else if (s == "--ctx") ctxs = list(val());
        else if (s == "--seqs") seqs = list(val());
        else if (s == "--chunks") chunks = list(val());
        else if (s == "--at") ats = list(val());
        else if (s == "--kv-gib") kv_gib = atof(val());
        else if (s == "--steps") steps = atoi(val());
        else if (s == "--seconds") seconds = atof(val());
        else return 2;
    }
    try {
        Gguf g(argv[1]);
        const std::vector<int32_t> pr = muse_test::read_ids(argv[2]);
        auto token_at = [&](long i) { return i == 0 ? pr[0] : pr[(size_t) (1 + (i - 1) % (long) (pr.size() - 1))]; };
        const size_t pos_bytes = gpu_model_traits(g).kv_bytes_per_position, page_bytes = pos_bytes * 64;
        const bool distinct = kind == "distinct";
        const int max_seq = *std::max_element(seqs.begin(), seqs.end());
        const int max_ctx = mode == "prefill" ? *std::max_element(ats.begin(), ats.end()) + 2048 : mode == "sustain" ? 16384 : *std::max_element(ctxs.begin(), ctxs.end());
        EngineOptions o;
        o.max_tokens = 2048, o.max_outputs = 1024, o.n_slots = max_seq + 4;
        o.max_positions = max_ctx + 4096;
        o.kv_pages = (int) (kv_gib * 1073741824.0 / (double) page_bytes);
        printf("muse_grid: mode %s, sequences are %s; products %s, attention %s, norms %s\n", mode.c_str(), mode == "prefill" ? "one" : kind.c_str(), muse_gemm_name(muse_gemm_family()),
               muse_attn_name(muse_attn_mode()), getenv("HOUSHO_MUSE_NORM") && *getenv("HOUSHO_MUSE_NORM") ? getenv("HOUSHO_MUSE_NORM") : "separate");
        printf("K/V: %zu B per position and distinct sequence; page pool %d pages = %.2f GiB\n", pos_bytes, o.kv_pages, o.kv_pages * (double) page_bytes / 1073741824.0);
        // K/V need of a cell in bytes: the base sequence + what the n sequences hold privately (+ the steps' new pages).
        // Ring (HOUSHO_MUSE_KV_RING=1): the 39 sliding layers keep at most 34 pages per sequence, the 13 full layers all.
        const bool ring = !getenv("HOUSHO_MUSE_KV_RING") || !*getenv("HOUSHO_MUSE_KV_RING") || atoi(getenv("HOUSHO_MUSE_KV_RING"));
        if (ring && !getenv("HOUSHO_MUSE_KV_REF_CTX")) setenv("HOUSHO_MUSE_KV_REF_CTX", std::to_string(max_ctx).c_str(), 1);   // the pool split (muse_model.h)
        const double pool_bytes = (double) o.kv_pages * (double) page_bytes - (ring ? (32.0 + o.n_slots) * (double) page_bytes * 0.75 : 0.0);
        auto need_bytes = [&](int n, int ctx) {
            const double pages = (double) (((long) ctx + 63) / 64 + 2);
            const double per = ring ? (pages * 0.25 + std::min(pages, 35.0) * 0.75) * (double) page_bytes : pages * (double) page_bytes;
            return per + (distinct ? n * per : n * 2.0 * (double) page_bytes);
        };
        auto fits = [&](int n, int ctx) { return need_bytes(n, ctx) <= pool_bytes; };
        printf("KV ring: %s\n", ring ? "ON (two pools: full layers 13,312 B per position kept, sliding layers 39,936 B per position for the window only)" : "off (one pool, every position of every layer kept)");
        if (mode == "decode") {
            printf("cells excluded before running (K/V beyond the pool):");
            int ex = 0;
            for (int ctx : ctxs)
                for (int n : seqs)
                    if (!fits(n, ctx)) printf("%s %d x %d (%.1f GiB)", ex++ ? "," : "", n, ctx, need_bytes(n, ctx) / 1073741824.0);
            printf("%s\n", ex ? "" : " none");
        }
        printf("GPU before load: %s (temperature C, SM clock, memory used)\n", smi().c_str());
        MuseGpu m(g, o);
        printf("loaded in %.1f s; GPU after load: %s\n%s", m.load_seconds, smi().c_str(), m.vram().table().c_str());
        printf("attention score workspace %.3f GiB\n", muse_attn_ws_bytes() / 1073741824.0);
        const int B = max_seq + 1, F = max_seq + 2;
        std::vector<int32_t> am;
        int at = 0;
        // the base sequence up to `target` positions (1,024-row chunks, one output)
        auto fill = [&](int target) {
            const double t0 = now();
            const int from = at;
            while (at < target) {
                const int n = std::min(1024, target - at);
                std::vector<int32_t> toks;
                for (int i = 0; i < n; ++i) toks.push_back(token_at((long) at + i));
                std::vector<char> w((size_t) n, 0);
                w.back() = 1;
                m.decode(toks, std::vector<int>((size_t) n, B), w, &am);
                at += n;
            }
            m.synchronize();
            if (at > from) printf("  (base sequence %d -> %d positions in %.1f s = %.0f tok/s, unprofiled; GPU %s)\n", from, at, now() - t0, (at - from) / (now() - t0), smi().c_str());
        };

        if (mode == "prefill") {
            std::sort(ats.begin(), ats.end());
            for (int P : ats) {
                fill(P);
                for (int cs : chunks) {
                    if (smi_temp(smi()) > 68) cool(68);
                    if (P > 0) m.fork(B, F);
                    const std::string before = smi();
                    m.synchronize(), muse_prof_reset(), muse_prof_enable(true);
                    const double t0 = now();
                    for (int k = 0; k < 2048; k += cs) {
                        std::vector<int32_t> toks;
                        for (int i = 0; i < cs; ++i) toks.push_back(token_at((long) P + k + i));
                        std::vector<char> want((size_t) cs, 0);
                        want.back() = 1;
                        m.decode(toks, std::vector<int>((size_t) cs, F), want, &am);
                    }
                    m.synchronize();
                    const double dt = now() - t0;
                    muse_prof_enable(false);
                    char what[96];
                    snprintf(what, sizeof what, "prefill %4d-row chunks at %5d..%5d", cs, P, P + 2047);
                    line(what, dt * 1000 / (2048 / cs), cs, before, smi());
                    m.release(F);
                }
            }
        } else if (mode == "decode") {
            std::sort(ctxs.begin(), ctxs.end());
            for (int ctx : ctxs) {
                fill(ctx);
                int made = 0;
                for (int n : seqs) {
                    char what[96];
                    snprintf(what, sizeof what, "decode %3d %s x context %5d", n, distinct ? "distinct" : "forks", ctx);
                    if (!fits(n, ctx)) {
                        printf("%-40s excluded: %.1f GiB of K/V\n", what, need_bytes(n, ctx) / 1073741824.0);
                        continue;
                    }
                    try {
                    const double tp = now();
                    for (; made < n; ++made) {
                        m.fork(B, made);
                        if (distinct) m.kv_privatize(made);
                    }
                    m.synchronize();
                    const double prep_s = now() - tp;
                    std::vector<int32_t> toks;
                    std::vector<int> slots;
                    for (int s = 0; s < n; ++s) slots.push_back(s), toks.push_back(token_at(1000 + 37 * s));     // different tokens: the sequences diverge
                    m.decode(toks, slots, {}, &am), toks = am;      // warm-up (and the copy of a shared last page)
                    m.synchronize();
                    if (smi_temp(smi()) > 68) cool(68);
                    const std::string before = smi();
                    muse_prof_reset(), muse_prof_enable(true);
                    const double t0 = now();
                    for (int k = 0; k < steps; ++k) m.decode(toks, slots, {}, &am), toks = am;
                    m.synchronize();
                    const double dt = (now() - t0) / steps;
                    muse_prof_enable(false);
                    line(what, dt * 1000, n, before, smi());
                    if (getenv("MUSE_GRID_HASH")) {
                        // one more step with all logits read back: FNV-1a over the bits of every row (compare runs
                        // that differ only in a kernel choice, e.g. HOUSHO_MUSE_ATTN_WS_MB)
                        std::vector<float> lg;
                        m.decode(toks, slots, {}, &am, &lg);
                        uint64_t h = 1469598103934665603ull, ht = 1469598103934665603ull;
                        const unsigned char * b = (const unsigned char *) lg.data();
                        for (size_t i = 0; i < lg.size() * sizeof(float); ++i) h = (h ^ b[i]) * 1099511628211ull;
                        for (int32_t x : toks) ht = (ht ^ (uint64_t) (uint32_t) x) * 1099511628211ull;
                        size_t bad = 0;
                        for (float x : lg) bad += !std::isfinite(x);
                        printf("HASH %s logits %016llx (%zu values, %zu not finite) tokens-in %016llx\n", what, (unsigned long long) h, lg.size(), bad, (unsigned long long) ht);
                    }
                    if (distinct && prep_s > 1) printf("  (private copies made in %.1f s)\n", prep_s);
                    } catch (const std::exception & e) {
                        muse_prof_enable(false);
                        printf("%-40s NOT RUN: %s\n", what, e.what());
                        break;
                    }
                }
                for (int s = 0; s < made; ++s) m.release(s);
            }
        } else if (mode == "sustain") {
            const int n = seqs[0];
            fill(2048);
            for (int s = 0; s < n; ++s) {
                m.fork(B, s);
                if (distinct) m.kv_privatize(s);
            }
            std::vector<int32_t> toks;
            std::vector<int> slots;
            for (int s = 0; s < n; ++s) slots.push_back(s), toks.push_back(token_at(1000 + 37 * s));
            m.decode(toks, slots, {}, &am), toks = am;
            m.synchronize();
            cool(68);
            printf("sustained decode: %d %s sequences from context %d, no pause, %.0f s; one line per 30 s\n", n, kind.c_str(), at, seconds);
            const double t_start = now();
            double t_win = t_start;
            long steps_win = 0, steps_all = 0;
            std::string before = smi();
            int n_thr = 0, n_win = 0;
            double thr_tok_s = 0, full_tok_s = 0;
            int n_full = 0;
            muse_prof_reset(), muse_prof_enable(true);
            while (now() - t_start < seconds) {
                m.decode(toks, slots, {}, &am), toks = am;
                ++steps_win, ++steps_all;
                if (now() - t_win >= 30) {
                    m.synchronize();
                    const double dt = now() - t_win;
                    muse_prof_enable(false);
                    const std::string after = smi();
                    char what[96];
                    snprintf(what, sizeof what, "t %3.0f-%3.0f s, ctx %5d, %d seqs", t_win - t_start, t_win - t_start + dt, m.position(0), n);
                    line(what, dt * 1000 / steps_win, n, before, after);
                    const double tok_s = n * steps_win / dt;
                    ++n_win;
                    if (std::min(smi_clock(before), smi_clock(after)) < 1400) ++n_thr, thr_tok_s += tok_s;
                    else ++n_full, full_tok_s += tok_s;
                    before = after, t_win = now(), steps_win = 0;
                    muse_prof_reset(), muse_prof_enable(true);
                }
            }
            m.synchronize();
            muse_prof_enable(false);
            const double total = now() - t_start;
            printf("SUSTAINED %d sequences: %ld steps in %.1f s = %.1f tok/s overall; context %d -> %d; windows at full clock %d (mean %.1f tok/s), throttled %d (mean %.1f tok/s); GPU end %s\n", n,
                   steps_all, total, n * steps_all / total, at, m.position(0), n_full, n_full ? full_tok_s / n_full : 0.0, n_thr, n_thr ? thr_tok_s / n_thr : 0.0, smi().c_str());
        } else {
            return 2;
        }
        printf("GPU at the end: %s\n", smi().c_str());
    } catch (const std::exception & e) {
        printf("EXCEPTION: %s\n", e.what());
        return 1;
    }
    return 0;
}
