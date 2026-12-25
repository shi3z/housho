// Muse Glimmer on the GPU: whole-model decode speed of n forked sequences that share a common prefix (the same
// physical K/V pages) and each hold a private context after it. Branch muse-spa; helpers as in tests/muse_grid.cpp.
//
//   muse_attn_forkgrid <model.gguf> <ids.txt> [--prefix a,b,..] [--private a,b,..] [--seqs a,b,..] [--kv-gib G]
//                      [--steps N] [--budget private positions per cell set] [--dry-run]
//
// Per prefix: the base sequence is evaluated to the prefix, --seqs(max) forks are made; per private size S the first
// n(S) forks are extended to prefix + S with their own tokens (n(S) = largest n with n * S <= budget; larger cells
// are listed as PRUNED), then n decode rows (one per fork) are timed for every n <= n(S). The attention kernel is
// the process's (HOUSHO_MUSE_ATTN). --dry-run: arguments and the ids file only (no GPU).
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
    std::vector<int> prefixes = {2048, 8192, 16384, 32768}, privates = {512, 2048, 8192}, seqs = {8, 32, 64};
    double kv_gib = 40;
    long budget = 140000;      // private positions evaluated per (prefix, private size): larger cells are pruned (slot time)
    int steps = 8, dry = 0, distinct = 0, cool_max = 10, ref_ctx = 4096;
    std::string mode = "forkdec";
    std::vector<int> chunks = {1024}, ats = {2048, 8192, 16384, 32768};
    double seconds = 210;
    for (int a = 3; a < argc; ++a) {
        const std::string s = argv[a];
        auto val = [&] { return a + 1 < argc ? argv[++a] : ""; };
        if (s == "--prefix") prefixes = list(val());
        else if (s == "--private") privates = list(val());
        else if (s == "--seqs") seqs = list(val());
        else if (s == "--kv-gib") kv_gib = atof(val());
        else if (s == "--steps") steps = atoi(val());
        else if (s == "--budget") budget = atol(val());
        else if (s == "--dry-run") dry = 1;
        else if (s == "--mode") mode = val();
        else if (s == "--distinct") distinct = 1;
        else if (s == "--chunks") chunks = list(val());
        else if (s == "--at") ats = list(val());
        else if (s == "--seconds") seconds = atof(val());
        else if (s == "--cool-max") cool_max = atoi(val());
        else if (s == "--ref-ctx") ref_ctx = atoi(val());
        else return 2;
    }
    try {
        std::sort(prefixes.begin(), prefixes.end()), std::sort(privates.begin(), privates.end()), std::sort(seqs.begin(), seqs.end());
        const std::vector<int32_t> pr = muse_test::read_ids(argv[2]);
        auto token_at = [&](long i) { return i == 0 ? pr[0] : pr[(size_t) (1 + (i - 1) % (long) (pr.size() - 1))]; };
        const int max_seq = seqs.back();
        // forks that get a private context of S positions: the largest n of --seqs with n * S <= budget
        auto n_for = [&](int S) {
            int n = 0;
            for (int x : seqs)
                if ((long) x * S <= budget) n = x;
            return n;
        };
        printf("muse_attn_forkgrid: decode rows of n forked sequences: common prefix (shared physical K/V pages) + private context of each fork; %d steps per cell\n", steps);
        for (int S : privates)
            for (int n : seqs)
                if (n > n_for(S)) printf("PRUNED (slot time, %ld private positions per cell set): %d forks x private %d at every prefix\n", budget, n, S);
        if (mode != "forkdec" && mode != "prefill" && mode != "sustain") return 2;
        std::sort(ats.begin(), ats.end());
        printf("mode %s%s; cool-down before a cell: at most %d s for <= 68 C\n", mode.c_str(), distinct ? ", every fork made private (plain sequences)" : "", cool_max);
        if (dry) {
            printf("dry run: %zu ids read, arguments parsed; nothing loaded\n", pr.size());
            return 0;
        }
        Gguf g(argv[1]);
        const size_t pos_bytes = gpu_model_traits(g).kv_bytes_per_position, page_bytes = pos_bytes * 64;
        const int max_ctx = mode == "prefill" ? ats.back() + 2048 : mode == "sustain" ? 16384 : prefixes.back() + privates.back() + 64;
        EngineOptions o;
        o.max_tokens = 2048, o.max_outputs = 1024, o.n_slots = max_seq + 4;
        o.max_positions = max_ctx + 4096;
        o.kv_pages = (int) (kv_gib * 1073741824.0 / (double) page_bytes);
        // the pool split between full and sliding layers: many forks with a private window each need the sliding part
        if (!getenv("HOUSHO_MUSE_KV_REF_CTX")) setenv("HOUSHO_MUSE_KV_REF_CTX", std::to_string(ref_ctx > 0 ? ref_ctx : max_ctx).c_str(), 1);
        printf("products %s, attention %s; page pool %d pages = %.2f GiB\n", muse_gemm_name(muse_gemm_family()), muse_attn_name(muse_attn_mode()), o.kv_pages, o.kv_pages * (double) page_bytes / 1073741824.0);
        printf("GPU before load: %s (temperature C, SM clock, memory used)\n", smi().c_str());
        MuseGpu m(g, o);
        printf("loaded in %.1f s; GPU after load: %s\n", m.load_seconds, smi().c_str());
        const int B = max_seq + 1, F = max_seq + 2;
        std::vector<int32_t> am;
        int at = 0;
        auto fill = [&](int P) {
            const double t0 = now();
            const int from = at;
            while (at < P) {
                const int n = std::min(1024, P - at);
                std::vector<int32_t> toks;
                for (int i = 0; i < n; ++i) toks.push_back(token_at((long) at + i));
                std::vector<char> w((size_t) n, 0);
                w.back() = 1;
                m.decode(toks, std::vector<int>((size_t) n, B), w, &am);
                at += n;
            }
            m.synchronize();
            if (at > from) printf("  (base sequence %d -> %d positions in %.1f s; GPU %s)\n", from, at, now() - t0, smi().c_str());
        };
        if (mode == "prefill") {
            // 2,048 new positions in chunks of C rows on top of a sequence that holds P positions (as tests/muse_grid.cpp)
            for (int P : ats) {
                if (P <= 0) throw std::runtime_error("prefill: --at positions must be > 0");
                fill(P);
                for (int cs : chunks) {
                    if (smi_temp(smi()) > 68) cool(68, cool_max);
                    m.fork(B, F);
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
                    snprintf(what, sizeof what, "PREFILL chunk=%d at=%d", cs, P);
                    line(what, dt * 1000 / (2048 / cs), cs, before, smi());
                    m.release(F);
                }
            }
            printf("MUSE_ATTN_FORKGRID DONE\n");
            return 0;
        }
        if (mode == "sustain") {
            const int n = max_seq;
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
            if (smi_temp(smi()) > 68) cool(68, cool_max);
            printf("sustained decode: %d sequences from context %d, no pause, %.0f s; one line per 30 s\n", n, at, seconds);
            const double t_start = now();
            double t_win = t_start;
            long steps_win = 0, steps_all = 0;
            std::string before = smi();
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
                    snprintf(what, sizeof what, "SUSTAIN t=%.0f-%.0f ctx=%d n=%d", t_win - t_start, t_win - t_start + dt, m.position(0), n);
                    line(what, dt * 1000 / steps_win, n, before, after);
                    before = after, t_win = now(), steps_win = 0;
                    muse_prof_reset(), muse_prof_enable(true);
                }
            }
            m.synchronize();
            muse_prof_enable(false);
            const double total = now() - t_start;
            printf("SUSTAINED %d sequences: %ld steps in %.1f s = %.1f tok/s overall; context -> %d; GPU end %s\n", n, steps_all, total, n * steps_all / total, m.position(0), smi().c_str());
            printf("MUSE_ATTN_FORKGRID DONE\n");
            return 0;
        }
        for (int P : prefixes) {
            fill(P);
            for (int s = 0; s < max_seq; ++s) {
                m.fork(B, s);
                if (distinct) m.kv_privatize(s);
            }
            m.synchronize();
            try {
                for (int S : privates) {
                    const int nS = S == 0 ? max_seq : n_for(S);
                    if (!nS) continue;
                    // private context: every fork of this cell set up to prefix + S positions (its own tokens)
                    const double t0 = now();
                    long done = 0;
                    for (;;) {
                        std::vector<int32_t> toks;
                        std::vector<int> slots;
                        std::vector<char> want;
                        for (int s = 0; s < nS && (int) toks.size() < 2048; ++s) {
                            const int have = m.position(s), n = std::min({1024, P + S - have, 2048 - (int) toks.size()});
                            if (n <= 0) continue;
                            for (int i = 0; i < n; ++i) toks.push_back(token_at(1000 + 37L * s + have + i)), slots.push_back(s), want.push_back(0);
                        }
                        if (toks.empty()) break;
                        want.back() = 1;
                        m.decode(toks, slots, want, &am);
                        done += (long) toks.size();
                    }
                    m.synchronize();
                    printf("  (private context: %d forks to %d + %d positions, %ld rows in %.1f s = %.0f tok/s, unprofiled; GPU %s)\n", nS, P, S, done, now() - t0, done / std::max(1e-9, now() - t0), smi().c_str());
                    for (int n : seqs) {
                        if (n > nS) continue;
                        std::vector<int32_t> toks;
                        std::vector<int> slots;
                        for (int s = 0; s < n; ++s) slots.push_back(s), toks.push_back(token_at(5000 + 37 * s));
                        m.decode(toks, slots, {}, &am), toks = am;      // warm-up
                        m.synchronize();
                        if (smi_temp(smi()) > 68) cool(68, cool_max);
                        const std::string before = smi();
                        muse_prof_reset(), muse_prof_enable(true);
                        const double t1 = now();
                        for (int k = 0; k < steps; ++k) m.decode(toks, slots, {}, &am), toks = am;
                        m.synchronize();
                        const double dt = (now() - t1) / steps;
                        muse_prof_enable(false);
                        char what[96];
                        snprintf(what, sizeof what, "FORKDEC n=%d prefix=%d private=%d kind=%s", n, P, S, distinct ? "plain" : "forks");
                        line(what, dt * 1000, n, before, smi());
                    }
                }
            } catch (const std::exception & e) {
                muse_prof_enable(false);
                printf("prefix %d NOT RUN further: %s\n", P, e.what());
            }
            for (int s = 0; s < max_seq; ++s) m.release(s);
        }
        printf("MUSE_ATTN_FORKGRID DONE\n");
    } catch (const std::exception & e) {
        printf("muse_attn_forkgrid: EXCEPTION: %s\n", e.what());
        return 1;
    }
    return 0;
}
