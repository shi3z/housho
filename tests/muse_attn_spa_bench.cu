// One-layer microbenchmark of shared-prefix attention for the GLOBAL layers of Muse Glimmer (32 query heads of 128
// values, 2 K/V heads, float16 pages of 64 positions) on synthetic K/V: the current kernels against the grouped
// families of src/native/cuda/muse_attn_spa.cu. See docs/muse-shared-prefix-attention.md.
//   a      current default (fast), every row with PRIVATE pages
//   b      current default (fast), rows referencing SHARED prefix pages (what forks / prefix snapshots give today)
//   fl     current flash (experimental), shared pages
//   sg     grouped, the arithmetic of fast (prefix / suffix chains joined through a carry record)
//   fg     grouped, the flash arithmetic (online softmax by page, 512-position segments merged)
//   tc0/1  Tensor Cores, q and weights as one / two float16 terms; parallel (p) and serial (s) form
// Sections: grid (batch x prefix x suffix x share), gsize (all rows in groups of g), prefill (rows of one sequence),
// agents (the shape of the real agent runs), invar (a row alone against the same row in a batch).
//   muse_attn_spa_bench [--sections grid,gsize,prefill,agents,invar] [--batch 8,16] [--prefix 2048,..] [--suffix 128,..]
//                       [--share 0,25,..] [--max-seconds 600]
// One line per cell, key=value; times in microseconds per LAYER for the whole batch (best of 3 launches).
#include "../src/native/cuda/muse_attn_spa.h"
#include "housho/native/cuda/stream.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

using namespace housho::native::cuda;

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
#define CK(x)                                                        \
    do {                                                             \
        cudaError_t e_ = (x);                                        \
        if (e_ != cudaSuccess) {                                     \
            fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)); \
            exit(1);                                                 \
        }                                                            \
    } while (0)

static std::string smi() {
    std::string s;
    FILE * p = popen("nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,clocks_throttle_reasons.active --format=csv,noheader 2>/dev/null", "r");
    if (!p) return "?";
    char buf[128];
    if (fgets(buf, sizeof buf, p)) s = buf;
    pclose(p);
    while (!s.empty() && (s.back() == '\n' || s.back() == ' ')) s.pop_back();
    for (char & c : s)
        if (c == ' ') c = '_';
    return s;
}
static void cool_wait(int above, int limit, int max_s) {
    if (atoi(smi().c_str()) <= above) return;
    const double t0 = now();
    while (atoi(smi().c_str()) > limit && now() - t0 < max_s) sleep(5);
    printf("# gpu %s after waiting %.0f s for <= %d C\n", smi().c_str(), now() - t0, limit);
}

__global__ void k_fill(__half * x, size_t n, unsigned seed) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned long long z = i * 0x9E3779B97F4A7C15ull + seed;
    z ^= z >> 31, z *= 0xBF58476D1CE4E5B9ull, z ^= z >> 29, z *= 0x94D049BB133111EBull, z ^= z >> 32;
    x[i] = __float2half_rn(((float) (z & 0xffffff) / 16777216.0f - 0.5f) * 3.4641f);
}

constexpr int H = 32, HD = 128, HKV = 2, PL = 64, KW = HKV * HD, NSEQ = 128, PPS = 768, MAXT = 1024;
constexpr size_t ROW = (size_t) H * HD;

struct Cell {
    std::string name;
    std::vector<int> slots, pos;
    std::vector<int> leader;    // per SLOT: the slot whose first share_pages pages it references (itself: private)
    int share_pages = 0;
    int max_pos() const { return *std::max_element(pos.begin(), pos.end()); }
};

struct Bench {
    __half * K = nullptr, * V = nullptr;
    int * table = nullptr, * slots = nullptr, * pos = nullptr;
    float * q = nullptr, * gate = nullptr, * out = nullptr;
    std::vector<int> tab_private, tab;
    std::vector<float> hq, hg;
    SpaDev dev;
    int fail = 0;
    int window = 0;
    int poison_mp = -1;     // >= 0: the workspaces of the grouped families are filled with NaN before the first launch of a timing

    MuseAttnArgs args() const {
        MuseAttnArgs a;
        a.K = K, a.V = V, a.table = table, a.slots = slots, a.pos = pos;
        a.max_pages = PPS, a.n_attn = 1, a.page_len = PL, a.kv_width = KW, a.layer = 0;
        a.n_head = H, a.hd = HD, a.per_kv = H / HKV, a.window = window, a.scale = (float) (1.0 / std::sqrt((double) HD));
        return a;
    }
    void set_table(const Cell & c, bool shared) {
        tab = tab_private;
        if (shared)
            for (int s = 0; s < NSEQ; ++s)
                if (c.leader[(size_t) s] != s)
                    for (int i = 0; i < c.share_pages; ++i) tab[(size_t) s * PPS + i] = tab_private[(size_t) c.leader[(size_t) s] * PPS + i];
        CK(cudaMemcpy(table, tab.data(), tab.size() * 4, cudaMemcpyHostToDevice));
    }
    void set_rows(const std::vector<int> & s, const std::vector<int> & p) {
        CK(cudaMemcpy(slots, s.data(), s.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(pos, p.data(), p.size() * 4, cudaMemcpyHostToDevice));
    }
    // best time of a launch in seconds; the output of the last launch in host. A shape that cannot be launched
    // (registers or shared memory of an SM): 1e30, reported once.
    double time(int T, const std::function<void()> & f, std::vector<float> & host, double budget = 0.1) {
        try {
            return time_(T, f, host, budget);
        } catch (const std::exception & e) {
            static int said = 0;
            if (said++ < 12) printf("# SKIP a form that cannot be launched: %s\n", e.what());
            cudaGetLastError();
            CK(cudaDeviceSynchronize());
            host.assign((size_t) T * ROW, NAN);
            return 1e30;
        }
    }
    double time_(int T, const std::function<void()> & f, std::vector<float> & host, double budget) {
        double best = 1e30, total = 0;
        for (int rep = 0; rep < 3; ++rep) {
            CK(cudaMemset(out, 0xff, (size_t) T * ROW * 4));
            if (poison_mp >= 0 && rep == 0) muse_spa_poison(dev, T, poison_mp);
            CK(cudaDeviceSynchronize());
            const double t0 = now();
            f();
            CK(cudaDeviceSynchronize());
            const double dt = now() - t0;
            best = std::min(best, dt), total += dt;
            if (rep >= 1 && total > budget) break;
        }
        host.resize((size_t) T * ROW);
        CK(cudaMemcpy(host.data(), out, host.size() * 4, cudaMemcpyDeviceToHost));
        return best;
    }
};

static bool g_trace = false;
#define TR(...) do { if (g_trace) printf("# trace " __VA_ARGS__), printf("\n"); } while (0)
static bool g_wide = false;     // every cell with all group sizes and both tc precisions
static bool same(const std::vector<float> & a, const std::vector<float> & b) { return a.size() == b.size() && memcmp(a.data(), b.data(), a.size() * 4) == 0; }
static void diff(const std::vector<float> & a, const std::vector<float> & b, double & dmax, double & dmean) {
    dmax = 0, dmean = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = std::fabs((double) a[i] - (double) b[i]);
        dmax = std::max(dmax, d), dmean += d;       // a NaN makes dmean NaN
    }
    dmean /= (double) a.size();
}

struct Best {
    double t = 1e30;
    std::string cfg = "-";
    int launches = 0;
    long loaded = 0;        // positions brought into shared memory per K/V head (K and V each), blocks counted
    void take(double tt, const std::string & c, int l, long ld) {
        if (tt < t) t = tt, cfg = c, launches = l, loaded = ld;
    }
};

// One cell: every variant, one output line.
static void measure(Bench & b, const Cell & c, const char * section, const std::string & extra, bool wide = false) {
    cool_wait(76, 68, 90);
    const double t_cell = now();
    wide = wide || g_wide;
    const int T = (int) c.slots.size(), mp = c.max_pos();
    const MuseAttnArgs a = b.args();
    b.set_rows(c.slots, c.pos);
    std::vector<float> o_a, o_b, o_fl, o, o_sg, o_fg, o_tc[2];
    MuseAttnPlan pf, ps, pfl;
    pf.family = 0, pf.max_pos = mp;
    ps.family = 0, ps.split = 0;
    pfl.family = 1, pfl.max_pos = mp;
    const size_t need = (size_t) T * H * ((size_t) mp / PL + 1) * PL * 4;
    const bool fits272 = need <= ((size_t) 272 << 20), fits2g = need <= ((size_t) 2048 << 20);
    TR("%s: fast private", c.name.c_str());
    b.set_table(c, false);
    const double t_a = b.time(T, [&] { muse_attn_fast(a, b.q, b.gate, b.out, T, pf); }, o_a);
    const double t_as = b.time(T, [&] { muse_attn_fast(a, b.q, b.gate, b.out, T, ps); }, o);
    TR("fast shared");
    b.set_table(c, true);
    const double t_b = b.time(T, [&] { muse_attn_fast(a, b.q, b.gate, b.out, T, pf); }, o_b);
    const double t_bs = b.time(T, [&] { muse_attn_fast(a, b.q, b.gate, b.out, T, ps); }, o);
    if (!same(o, o_b)) ++b.fail, printf("# FAIL %s: fast streaming != fast split\n", c.name.c_str());
    TR("flash");
    const double t_fl = b.time(T, [&] { muse_attn_fast(a, b.q, b.gate, b.out, T, pfl); }, o_fl);

    std::string tc_first[2];
    Best sg, fg, tc[2], tcn[2], tc_sync;     // tcn: tensor cores with NO grouping (items of one row only): the kernel without the sharing
    int bad_sg = 0, bad_fg = 0, bad_tc = 0, n_group_rows = 0;
    long pos_rows = 0, pos_unique = 0;
    double plan_us[3] = {0, 0, 0}, upload_us = 0;
    int items[4] = {0, 0, 0, 0};
    const int gcaps[3] = {2, 4, 8};     // scalar blocks: 2 and 4 rows; tensor-core blocks: 4 and 8 rows (registers of an SM)
    b.poison_mp = mp;
    for (int gi = 0; gi < 3; ++gi) {
        SpaPlan plan;
        double best_plan = 1e30;
        for (int rep = 0; rep < 3; ++rep) {
            muse_spa_plan(b.tab.data(), PPS, c.slots.data(), c.pos.data(), T, gcaps[gi], plan);
            best_plan = std::min(best_plan, plan.host_s);
        }
        plan_us[gi] = best_plan * 1e6;
        TR("planned gcap %d", gcaps[gi]);
        const double u0 = now();
        muse_spa_upload(b.dev, plan);
        if (gi == 2) {
            upload_us = (now() - u0) * 1e6;
            items[0] = (int) plan.seg_group.size(), items[1] = (int) plan.seg_single.size(), items[2] = (int) plan.run_group.size(), items[3] = (int) plan.run_single.size();
            for (auto & it : plan.run_group) n_group_rows += it.n;
        }
        pos_rows = plan.pos_rows, pos_unique = plan.pos_unique;
        const bool groups = !plan.seg_group.empty();
        char cfg[64];
        if (gi == 1 || (gi == 0 && wide && groups))
            for (int hpb : {4, 8, 16}) {
                SpaRun r;
                r.hpb_g = hpb, r.hpb_s = hpb;
                snprintf(cfg, sizeof cfg, "g%d/h%d", gcaps[gi], hpb);
                TR("scalar %s", cfg);
                if (muse_spa_fits(b.dev, kSpaSg, 0, T, mp, H)) {
                    r.family = kSpaSg;
                    int l = 0;
                    const double t = b.time(T, [&] { l = muse_attn_spa(a, b.q, b.gate, b.out, T, mp, b.dev, r); }, o_sg);
                    if (t < 1e29 && !same(o_sg, o_b)) ++bad_sg;
                    sg.take(t, cfg, l, (plan.pos_loaded_seg + plan.pos_loaded_run) / 2 * (16 / hpb));
                }
                if (muse_spa_fits(b.dev, kSpaFg, 0, T, mp, H)) {
                    TR("fg");
                    r.family = kSpaFg;
                    int l = 0;
                    const double t = b.time(T, [&] { l = muse_attn_spa(a, b.q, b.gate, b.out, T, mp, b.dev, r); }, o_fg);
                    if (t < 1e29 && !same(o_fg, o_fl)) ++bad_fg;
                    fg.take(t, cfg, l, plan.pos_loaded_seg * (16 / hpb));
                }
            }
        if (gi == 2 || (gi == 1 && wide && groups))
            for (int lo = 0; lo < 2; ++lo)
                for (int serial = 0; serial < 2; ++serial)
                    for (int nws : {1, 4, 14}) {     // 14: 4 warps and cp.async
                        if (nws >= 4 && gi != 2) continue;
                        if (!muse_spa_fits(b.dev, kSpaTc, serial, T, mp, H)) continue;
                        SpaRun r;
                        r.family = kSpaTc, r.lo = lo, r.serial = serial, r.nw_s = nws % 10, r.async = nws / 10;
                        snprintf(cfg, sizeof cfg, "g%d/s%d/%s%s", gcaps[gi], nws % 10, serial ? "ser" : "par", r.async ? "/ca" : "");
                        TR("tc%d %s", lo, cfg);
                        int l = 0;
                        const double t = b.time(T, [&] { l = muse_attn_spa(a, b.q, b.gate, b.out, T, mp, b.dev, r); }, o);
                        if (t >= 1e29) continue;
                        if (o_tc[lo].empty()) o_tc[lo] = o, tc_first[lo] = cfg;
                        else if (!same(o, o_tc[lo])) {
                            double dm, da;
                            diff(o, o_tc[lo], dm, da);
                            ++bad_tc, printf("# TCDIFF %s: tc%d %s vs %s: max %.3e mean %.3e\n", c.name.c_str(), lo, cfg, tc_first[lo].c_str(), dm, da);
                        }
                        tc[lo].take(t, cfg, l, serial ? plan.pos_loaded_run : plan.pos_loaded_seg);
                        if (lo == 1 && !r.async) tc_sync.take(t, cfg, l, 0);
                    }
    }
    if (items[0]) {
        // the same tensor-core kernels on a plan without groups (every row its own items): what Tensor Cores give
        // without any sharing of loads
        SpaPlan plan;
        muse_spa_plan(b.tab.data(), PPS, c.slots.data(), c.pos.data(), T, 1, plan);
        muse_spa_upload(b.dev, plan);
        for (int lo = wide ? 0 : 1; lo < 2; ++lo)
            for (int serial = 0; serial < 2; ++serial)
                for (int nws : {1, 4, 14}) {
                    if (!muse_spa_fits(b.dev, kSpaTc, serial, T, mp, H)) continue;
                    SpaRun r;
                    r.family = kSpaTc, r.lo = lo, r.serial = serial, r.nw_s = nws % 10, r.async = nws / 10;
                    char cfg[64];
                    snprintf(cfg, sizeof cfg, "g1/s%d/%s%s", nws % 10, serial ? "ser" : "par", r.async ? "/ca" : "");
                    int l = 0;
                    const double t = b.time(T, [&] { l = muse_attn_spa(a, b.q, b.gate, b.out, T, mp, b.dev, r); }, o);
                    if (t < 1e29 && !o_tc[lo].empty() && !same(o, o_tc[lo])) {
                        double dm, da;
                        diff(o, o_tc[lo], dm, da);
                        ++bad_tc, printf("# TCDIFF %s: tc%d %s vs %s: max %.3e mean %.3e\n", c.name.c_str(), lo, cfg, tc_first[lo].c_str(), dm, da);
                    }
                    tcn[lo].take(t, cfg, l, serial ? plan.pos_loaded_run : plan.pos_loaded_seg);
                }
    } else tcn[0] = tc[0], tcn[1] = tc[1];
    b.poison_mp = -1;
    // the engine's form (muse_attn_fast, family 2 = HOUSHO_MUSE_ATTN=tc), as it launches itself: must give the tc1 bits
    MuseAttnPlan pt;
    pt.family = 2, pt.max_pos = mp;
    const double t_tci = b.time(T, [&] { muse_attn_fast(a, b.q, b.gate, b.out, T, pt); }, o);
    const bool tci_same = !o_tc[1].empty() && same(o, o_tc[1]);
    if (!tci_same) ++bad_tc;
    b.fail += bad_sg + bad_fg + bad_tc;
    double d_fl[2], d_t0[2] = {NAN, NAN}, d_t1[2] = {NAN, NAN}, mean_abs = 0;
    diff(o_fl, o_b, d_fl[0], d_fl[1]);
    if (!o_tc[0].empty()) diff(o_tc[0], o_b, d_t0[0], d_t0[1]);
    if (!o_tc[1].empty()) diff(o_tc[1], o_b, d_t1[0], d_t1[1]);
    for (float v : o_b) mean_abs += std::fabs(v);
    mean_abs /= (double) o_b.size();
    const double flop = (double) pos_rows * 16384.0;     // 32 heads x 128 x (score + sum) x 2 per attended position
    auto us = [](double t) { return t >= 1e29 ? -1.0 : t * 1e6; };
    printf("CELL sec=%s %s T=%d maxpos=%d pos_rows=%ld pos_unique=%ld group_rows=%d fits272=%d fits2g=%d"
           " a_us=%.1f a_stream_us=%.1f b_us=%.1f b_stream_us=%.1f fl_us=%.1f"
           " sg_us=%.1f sg_cfg=%s sg_launch=%d sg_loaded=%ld sg_bits=%s"
           " fg_us=%.1f fg_cfg=%s fg_launch=%d fg_loaded=%ld fg_bits=%s"
           " tc0_us=%.1f tc0_cfg=%s tc0_launch=%d tc0_loaded=%ld tc1_us=%.1f tc1_cfg=%s tc1_loaded=%ld tcn0_us=%.1f tcn0_cfg=%s tcn1_us=%.1f tcn1_cfg=%s tc_bits=%s"
           " d_fl=%.2e/%.2e d_tc0=%.2e/%.2e d_tc1=%.2e/%.2e mean_abs_out=%.3e"
           " plan_us=%.1f/%.1f/%.1f upload_us=%.1f items=%d/%d/%d/%d"
           " tci_us=%.1f tci_bits=%s tc1_sync_us=%.1f fast_gflops=%.0f tc0_tflops=%.1f tc1_tflops=%.1f cell_s=%.1f gpu=%s\n",
           section, extra.c_str(), T, mp, pos_rows, pos_unique, n_group_rows, (int) fits272, (int) fits2g,
           us(t_a), us(t_as), us(t_b), us(t_bs), us(t_fl),
           us(sg.t), sg.cfg.c_str(), sg.launches, sg.loaded, sg.t >= 1e29 ? "n/a" : bad_sg ? "DIFFERENT" : "identical_to_fast",
           us(fg.t), fg.cfg.c_str(), fg.launches, fg.loaded, fg.t >= 1e29 ? "n/a" : bad_fg ? "DIFFERENT" : "identical_to_flash",
           us(tc[0].t), tc[0].cfg.c_str(), tc[0].launches, tc[0].loaded, us(tc[1].t), tc[1].cfg.c_str(), tc[1].loaded, us(tcn[0].t), tcn[0].cfg.c_str(), us(tcn[1].t), tcn[1].cfg.c_str(),
           bad_tc ? "FORMS_DIFFER" : "all_forms_identical",
           d_fl[0], d_fl[1], d_t0[0], d_t0[1], d_t1[0], d_t1[1], mean_abs,
           plan_us[0], plan_us[1], plan_us[2], upload_us, items[0], items[1], items[2], items[3],
           us(t_tci), tci_same ? "identical_to_tc1" : "DIFFERENT", us(tc_sync.t), flop / std::min(t_b, t_bs) / 1e9, flop / tc[0].t / 1e12, flop / tc[1].t / 1e12, now() - t_cell, smi().c_str());
}

// The engine's tensor-core attention in every form against fast and flash, global (window 0) or window layer.
static void measure_tci(Bench & b, const Cell & c, int window, const std::string & extra) {
    cool_wait(76, 68, 90);
    const int T = (int) c.slots.size(), mp = c.max_pos();
    b.window = window;
    const MuseAttnArgs a = b.args();
    b.set_table(c, true);
    b.set_rows(c.slots, c.pos);
    std::vector<float> o_f, o_fl, o, o_ref;
    MuseAttnPlan pf, pfl, pt;
    pf.family = 0, pf.max_pos = mp, pfl.family = 1, pfl.max_pos = mp, pt.family = 2, pt.max_pos = mp;
    const double t_f = b.time(T, [&] { muse_attn_fast(a, b.q, b.gate, b.out, T, pf); }, o_f);
    const double t_fl = b.time(T, [&] { muse_attn_fast(a, b.q, b.gate, b.out, T, pfl); }, o_fl);
    const double t_auto = b.time(T, [&] { muse_attn_fast(a, b.q, b.gate, b.out, T, pt); }, o_ref);
    Best best;
    int bad = 0;
    std::string all;
    for (int form : {1, 0})
        for (int nw : {1, 2, 4})
            for (int as : {0, 1}) {
                MuseAttnPlan p2 = pt;
                p2.split = form, p2.b1 = nw, p2.cp = as + 1;
                char cfg[64];
                snprintf(cfg, sizeof cfg, "%s/w%d%s", form ? "par" : "ser", nw, as ? "/ca" : "");
                const double t = b.time(T, [&] { muse_attn_fast(a, b.q, b.gate, b.out, T, p2); }, o);
                if (t >= 1e29) continue;
                if (!same(o, o_ref)) ++bad, printf("# TCIDIFF %s window %d: %s differs from the default launch\n", extra.c_str(), window, cfg);
                best.take(t, cfg, 0, 0);
                char one[96];
                snprintf(one, sizeof one, "%s%s:%.1f", all.empty() ? "" : ",", cfg, t * 1e6);
                all += one;
            }
    b.fail += bad;
    double d[2], dfl[2];
    diff(o_ref, o_f, d[0], d[1]);
    diff(o_fl, o_f, dfl[0], dfl[1]);
    long posr = 0;
    for (int i = 0; i < T; ++i) posr += c.pos[(size_t) i] - (window > 0 ? std::max(0, c.pos[(size_t) i] - window + 1) : 0) + 1;
    const size_t need = (size_t) T * H * (size_t) (window > 0 ? std::min(mp / PL + 1, (window + PL - 2) / PL + 1) : mp / PL + 1) * PL * 4;
    printf("TCI %s window=%d T=%d maxpos=%d pos_rows=%ld fits272=%d fast_us=%.1f fl_us=%.1f tci_us=%.1f tci_best_us=%.1f tci_best=%s tci_bits=%s d_tci=%.2e/%.2e d_fl=%.2e/%.2e tflops=%.1f forms=%s gpu=%s\n",
           extra.c_str(), window, T, mp, posr, (int) (need <= ((size_t) 272 << 20)), t_f * 1e6, t_fl * 1e6, t_auto * 1e6, best.t * 1e6, best.cfg.c_str(), bad ? "FORMS_DIFFER" : "all_forms_identical",
           d[0], d[1], dfl[0], dfl[1], (double) posr * 16384.0 / t_auto / 1e12, all.c_str(), smi().c_str());
    b.window = 0;
}

// B rows, one per sequence, all at position prefix + suffix - 1; n_shared of them in n_groups groups whose members
// reference the same pages for the first `prefix` positions; the others private. Shared rows are spread over the batch.
static Cell decode_cell(int B, int prefix, int suffix, int n_shared, int n_groups) {
    Cell c;
    c.leader.resize(NSEQ);
    for (int s = 0; s < NSEQ; ++s) c.leader[(size_t) s] = s;
    c.share_pages = prefix / PL;
    std::vector<int> order((size_t) B);
    for (int i = 0; i < B; ++i) order[(size_t) i] = (int) (((long) i * 37 + 11) % B);   // a fixed permutation when gcd(37, B) = 1
    if (B % 37 == 0)
        for (int i = 0; i < B; ++i) order[(size_t) i] = i;
    for (int k = 0; k < n_shared; ++k) {
        const int g = k % n_groups;
        c.leader[(size_t) order[(size_t) k]] = order[(size_t) g];
    }
    for (int i = 0; i < B; ++i) c.slots.push_back(i), c.pos.push_back(prefix + suffix - 1);
    return c;
}


// ---- acc: the attention output of every kernel family against a float64 evaluation of the same sum.
// One sequence of 32,768 positions with float32 K / V (normal, sigma 1) and their float16 rounding; 16 rows at
// spread positions; q normal with sigma qs (score sigma = qs: 3 = sharp, 0.5 = flat softmax).
//   ref16: float64 arithmetic on the float16 K / V (what a kernel that reads float16 rows should give)
//   ref32: float64 arithmetic on the float32 K / V (what float32 storage would give)
static void ref64(const std::vector<float> & K, const std::vector<float> & V, const std::vector<float> & q, const std::vector<float> & gate, const std::vector<int> & pos, int window,
                  std::vector<double> & out) {
    const int T = (int) pos.size();
    out.assign((size_t) T * ROW, 0.0);
    const double scale = 1.0 / std::sqrt((double) HD);
    #pragma omp parallel for schedule(dynamic)
    for (int th = 0; th < T * H; ++th) {
        const int t = th / H, h = th % H, kvh = h / (H / HKV), p = pos[(size_t) t], lo = window > 0 ? std::max(0, p - window + 1) : 0;
        const float * qr = q.data() + ((size_t) t * H + h) * HD;
        std::vector<double> sc((size_t) (p - lo + 1));
        double m = -1e300;
        for (int j = lo; j <= p; ++j) {
            const float * kr = K.data() + ((size_t) j * HKV + kvh) * HD;
            double a = 0;
            for (int d = 0; d < HD; ++d) a += (double) qr[d] * (double) kr[d];
            sc[(size_t) (j - lo)] = a * scale, m = std::max(m, a * scale);
        }
        double tot = 0, acc[HD];
        for (int d = 0; d < HD; ++d) acc[d] = 0;
        for (int j = lo; j <= p; ++j) {
            const double w = std::exp(sc[(size_t) (j - lo)] - m);
            const float * vr = V.data() + ((size_t) j * HKV + kvh) * HD;
            tot += w;
            for (int d = 0; d < HD; ++d) acc[d] += w * (double) vr[d];
        }
        for (int d = 0; d < HD; ++d) {
            const size_t at = ((size_t) t * H + h) * HD + d;
            out[at] = acc[d] / tot / (1.0 + std::exp(-(double) gate[at]));
        }
    }
}
static void acc_line(const char * what, const char * against, const std::vector<float> & o, const std::vector<double> & r, const char * extra) {
    double dmax = 0, dsum = 0, d2 = 0, r2 = 0, rabs = 0;
    bool nan = false;
    for (size_t i = 0; i < o.size(); ++i) {
        const double d = std::fabs((double) o[i] - r[i]);
        if (!(d == d)) nan = true;
        dmax = std::max(dmax, d), dsum += d, d2 += d * d, r2 += r[i] * r[i], rabs += std::fabs(r[i]);
    }
    printf("ACC %s kernel=%s against=%s max_abs=%.3e mean_abs=%.3e rel_rms=%.3e ref_mean_abs=%.3e%s\n", extra, what, against, dmax, dsum / (double) o.size(), std::sqrt(d2 / r2),
           rabs / (double) o.size(), nan ? " NAN" : "");
}
static void acc_section() {
    const int NP = 32768, T = 16;
    const std::vector<int> pos = {33, 700, 2047, 2048, 4095, 5000, 8191, 12000, 16383, 20000, 24000, 28000, 30000, 32000, 32700, 32767};
    const size_t n = (size_t) NP * KW;
    std::vector<float> K32(n), V32(n), K16(n), V16(n);
    std::vector<__half> hk(n), hv(n);
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (size_t i = 0; i < n; ++i) {
        K32[i] = nd(rng), V32[i] = nd(rng);
        hk[i] = __float2half(K32[i]), hv[i] = __float2half(V32[i]);
        K16[i] = __half2float(hk[i]), V16[i] = __half2float(hv[i]);
    }
    __half * dK16, * dV16;
    float * dK32, * dV32, * dq, * dg, * dout;
    int * dtab, * dsl, * dpos;
    CK(cudaMalloc(&dK16, n * 2)); CK(cudaMalloc(&dV16, n * 2)); CK(cudaMalloc(&dK32, n * 4)); CK(cudaMalloc(&dV32, n * 4));
    CK(cudaMalloc(&dq, (size_t) T * ROW * 4)); CK(cudaMalloc(&dg, (size_t) T * ROW * 4)); CK(cudaMalloc(&dout, (size_t) T * ROW * 4));
    CK(cudaMalloc(&dtab, NP / PL * 4)); CK(cudaMalloc(&dsl, T * 4)); CK(cudaMalloc(&dpos, T * 4));
    CK(cudaMemcpy(dK16, hk.data(), n * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dV16, hv.data(), n * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dK32, K32.data(), n * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dV32, V32.data(), n * 4, cudaMemcpyHostToDevice));
    std::vector<int> tab(NP / PL), sl(T, 0);
    for (int i = 0; i < NP / PL; ++i) tab[(size_t) i] = i;
    CK(cudaMemcpy(dtab, tab.data(), tab.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dsl, sl.data(), T * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dpos, pos.data(), T * 4, cudaMemcpyHostToDevice));
    std::vector<float> hg((size_t) T * ROW), hq((size_t) T * ROW), o((size_t) T * ROW);
    for (float & v : hg) v = nd(rng);
    CK(cudaMemcpy(dg, hg.data(), hg.size() * 4, cudaMemcpyHostToDevice));
    for (double qs : {3.0, 1.0, 0.3})
        for (int window : {0, 2048}) {
            std::mt19937 r2(101);
            for (float & v : hq) v = nd(r2) * (float) qs;
            CK(cudaMemcpy(dq, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice));
            std::vector<double> ref16, ref32;
            ref64(K16, V16, hq, hg, pos, window, ref16);
            ref64(K32, V32, hq, hg, pos, window, ref32);
            char ex[96];
            snprintf(ex, sizeof ex, "score_sigma=%.1f window=%d rows=%d", qs, window, T);
            {
                std::vector<float> f16(ref16.size());
                for (size_t i = 0; i < f16.size(); ++i) f16[i] = (float) ref16[i];
                acc_line("float64_on_float16_KV(storage_rounding_only)", "ref32", f16, ref32, ex);
            }
            MuseAttnArgs a;
            a.K = dK16, a.V = dV16, a.table = dtab, a.slots = dsl, a.pos = dpos;
            a.max_pages = NP / PL, a.n_attn = 1, a.page_len = PL, a.kv_width = KW, a.layer = 0;
            a.n_head = H, a.hd = HD, a.per_kv = H / HKV, a.window = window, a.scale = (float) (1.0 / std::sqrt((double) HD));
            auto run = [&](const char * name, const std::function<void()> & f, bool f32) {
                CK(cudaMemset(dout, 0xff, o.size() * 4));
                try {
                    f();
                    CK(cudaDeviceSynchronize());
                } catch (const std::exception & e) {
                    printf("ACC %s kernel=%s NOT RUN: %s\n", ex, name, e.what());
                    cudaGetLastError();
                    return;
                }
                CK(cudaMemcpy(o.data(), dout, o.size() * 4, cudaMemcpyDeviceToHost));
                if (!f32) acc_line(name, "ref16", o, ref16, ex);
                acc_line(name, "ref32", o, ref32, ex);
            };
            run("ref", [&] { muse_attn_ref(a, dq, dg, dout, T); }, false);
            for (int fam : {0, 1, 2}) {
                MuseAttnPlan pl;
                pl.family = fam, pl.max_pos = 32767;
                muse_attn_tc_diag(0);
                run(fam == 0 ? "fast" : fam == 1 ? "flash" : "tc", [&] { muse_attn_fast(a, dq, dg, dout, T, pl); }, false);
            }
            for (int dgm : {2, 4, 6, 8, 14}) {
                char nm[32];
                snprintf(nm, sizeof nm, "tc_diag%d", dgm);
                muse_attn_tc_diag(dgm);
                run(nm, [&] { muse_attn_tc(a, dq, dg, dout, T, 32767); }, false);
            }
            MuseAttnArgs a32 = a;
            a32.K = dK32, a32.V = dV32;
            for (int dgm : {1, 7, 15}) {
                char nm[32];
                snprintf(nm, sizeof nm, "tc_diag%d_float32KV", dgm);
                muse_attn_tc_diag(dgm);
                run(nm, [&] { muse_attn_tc(a32, dq, dg, dout, T, 32767); }, true);
            }
            muse_attn_tc_diag(0);
            fflush(stdout);
        }
    printf("# ACC kernels: ref, fast = exact maximum first, float32 sums in position order; flash = float32 online softmax by page, 512-position segments merged; tc = Tensor Cores,\n"
           "# q and weights as two float16 terms; tc_diag bits: 1 float32 K/V rows (two float16 terms each), 2 three float16 terms of q and weights, 4 weights scaled by 2^14 before the split,\n"
           "# 8 scores as float32 fma chains (no Tensor-Core QK product)\n");
}

static std::vector<int> ints(const std::string & s) {
    std::vector<int> v;
    std::stringstream ss(s);
    std::string x;
    while (std::getline(ss, x, ',')) v.push_back(atoi(x.c_str()));
    return v;
}

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    setenv("HOUSHO_MUSE_ATTN_WS_MB", "2048", 0);
    std::string sections = "grid,gsize,prefill,forkpf,agents,invar,tci";
    std::vector<int> batches = {1, 8, 16, 32, 64, 128}, prefixes = {2048, 8192, 16384, 32768}, suffixes = {128, 512, 2048, 8192}, shares = {0, 25, 50, 75, 90, 97, 100};
    double max_s = 600;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string k = argv[i], v = argv[i + 1];
        if (k == "--sections") sections = v;
        else if (k == "--batch") batches = ints(v);
        else if (k == "--prefix") prefixes = ints(v);
        else if (k == "--suffix") suffixes = ints(v);
        else if (k == "--share") shares = ints(v);
        else if (k == "--max-seconds") max_s = atof(v.c_str());
        else if (k == "--trace") g_trace = atoi(v.c_str()) != 0;
        else if (k == "--wide") g_wide = atoi(v.c_str()) != 0;
        else {
            fprintf(stderr, "unknown option %s\n", k.c_str());
            return 2;
        }
    }
    const double t_begin = now();
    auto has = [&](const char * s) { return ("," + sections + ",").find(std::string(",") + s + ",") != std::string::npos; };
    Bench b;
    const size_t n_kv = (size_t) NSEQ * PPS * PL * KW;
    printf("# muse_attn_spa_bench: pool of %d x %d pages, K and V %.2f GiB each; gpu %s\n", NSEQ, PPS, n_kv * 2 / 1073741824.0, smi().c_str());
    CK(cudaMalloc(&b.K, n_kv * 2));
    CK(cudaMalloc(&b.V, n_kv * 2));
    CK(cudaMalloc(&b.table, (size_t) NSEQ * PPS * 4));
    CK(cudaMalloc(&b.slots, MAXT * 4));
    CK(cudaMalloc(&b.pos, MAXT * 4));
    CK(cudaMalloc(&b.q, (size_t) MAXT * ROW * 4));
    CK(cudaMalloc(&b.gate, (size_t) MAXT * ROW * 4));
    CK(cudaMalloc(&b.out, (size_t) MAXT * ROW * 4));
    k_fill<<<(unsigned) ((n_kv + 255) / 256), 256>>>(b.K, n_kv, 1u);
    k_fill<<<(unsigned) ((n_kv + 255) / 256), 256>>>(b.V, n_kv, 2u);
    b.tab_private.resize((size_t) NSEQ * PPS);
    for (int s = 0; s < NSEQ; ++s)
        for (int i = 0; i < PPS; ++i) b.tab_private[(size_t) s * PPS + i] = i * NSEQ + (s * 37 + i * 11) % NSEQ;
    {
        std::mt19937 rng(7);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        b.hq.resize((size_t) MAXT * ROW), b.hg.resize((size_t) MAXT * ROW);
        for (float & v : b.hq) v = nd(rng) * 3.0f;
        for (float & v : b.hg) v = nd(rng);
        CK(cudaMemcpy(b.q, b.hq.data(), b.hq.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(b.gate, b.hg.data(), b.hg.size() * 4, cudaMemcpyHostToDevice));
    }
    muse_spa_ws_alloc(b.dev, MAXT, (size_t) 3072 << 20, (size_t) 2048 << 20);
    CK(cudaDeviceSynchronize());
    printf("# times: microseconds per layer for the whole batch, best of 3 launches; a = fast on private pages, b = fast on shared pages (score workspace 2,048 MiB;\n"
           "# fits272 = the scores fit the product default of 272 MiB, otherwise the product runs the streaming form = *_stream_us); d_x = max/mean |x - b| of the output\n");
    int pruned = 0;
    auto over = [&] { return now() - t_begin > max_s; };

    if (has("grid"))
        for (int B : batches)
            for (int P : prefixes)
                for (int S : suffixes)
                    for (int sh : shares) {
                        const int n_sh = (int) std::lround(B * sh / 100.0);
                        if (sh > 0 && n_sh < 2) continue;
                        if (over()) {
                            ++pruned;
                            continue;
                        }
                        const int ng = sh == 100 ? 1 : n_sh >= 8 ? 2 : 1;
                        Cell c = decode_cell(B, P, S, n_sh, ng);
                        char ex[160];
                        snprintf(ex, sizeof ex, "B=%d prefix=%d suffix=%d share=%d n_shared=%d groups=%d gsize=%d", B, P, S, sh, n_sh, n_sh ? ng : 0, n_sh ? n_sh / ng : 1);
                        c.name = ex;
                        measure(b, c, "grid", ex);
                    }
    if (has("gsize"))
        for (int B : {16, 64})
            for (int P : {2048, 8192, 32768})
                for (int g : {1, 2, 4, 8, 16, 32, 64}) {
                    if (g > B) continue;
                    if (over()) {
                        ++pruned;
                        continue;
                    }
                    Cell c = decode_cell(B, P, 512, g == 1 ? 0 : B, B / g);
                    char ex[160];
                    snprintf(ex, sizeof ex, "B=%d prefix=%d suffix=%d share=%d n_shared=%d groups=%d gsize=%d", B, P, 512, g == 1 ? 0 : 100, g == 1 ? 0 : B, g == 1 ? 0 : B / g, g);
                    c.name = ex;
                    measure(b, c, "gsize", ex, true);
                }
    if (has("prefill"))
        for (int ctx : {2048, 8192, 16384, 32768})
            for (int R : {64, 256, 1024}) {
                if (over()) {
                    ++pruned;
                    continue;
                }
                Cell c;
                c.leader.resize(NSEQ);
                for (int s = 0; s < NSEQ; ++s) c.leader[(size_t) s] = s;
                for (int i = 0; i < R; ++i) c.slots.push_back(0), c.pos.push_back(ctx - R + i);
                char ex[160];
                snprintf(ex, sizeof ex, "rows=%d ctx=%d", R, ctx);
                c.name = ex;
                measure(b, c, "prefill", ex);
            }
    if (has("forkpf"))
        // prompt rows of forked agents: G sequences share the first P positions, each then has 512 private positions
        // and evaluates a chunk of R rows of its own
        for (int P : {8192, 32768})
            for (int G : {4, 16, 64})
                for (int R : {16, 64}) {
                    if (G * R > MAXT) continue;
                    if (over()) {
                        ++pruned;
                        continue;
                    }
                    Cell c;
                    c.leader.assign(NSEQ, 0);
                    for (int s = G; s < NSEQ; ++s) c.leader[(size_t) s] = s;
                    c.share_pages = P / PL;
                    for (int g = 0; g < G; ++g)
                        for (int i = 0; i < R; ++i) c.slots.push_back(g), c.pos.push_back(P + 512 + i);
                    char ex[160];
                    snprintf(ex, sizeof ex, "agents=%d rows_each=%d prefix=%d", G, R, P);
                    c.name = ex;
                    measure(b, c, "forkpf", ex);
                }
    if (has("acc")) acc_section();
    if (has("tci")) {
        // the engine's form: decode rows and prompt chunks, global and window layers
        auto own = [] {
            Cell c;
            c.leader.resize(NSEQ);
            for (int s = 0; s < NSEQ; ++s) c.leader[(size_t) s] = s;
            return c;
        };
        for (int window : {0, 2048}) {
            for (int ctx : {2048, 8192, 32768})
                for (int B : {1, 8, 16, 64, 128}) {
                    if (over()) {
                        ++pruned;
                        continue;
                    }
                    Cell c = own();
                    for (int i = 0; i < B; ++i) c.slots.push_back(i), c.pos.push_back(ctx - 1 - 3 * i);    // partial pages, positions differ
                    char ex[160];
                    snprintf(ex, sizeof ex, "mode=decode rows=%d ctx=%d", B, ctx);
                    measure_tci(b, c, window, ex);
                }
            for (int ctx : {2048, 4096, 8192, 16384, 32768})
                for (int R : {256, 1024}) {
                    if (over()) {
                        ++pruned;
                        continue;
                    }
                    Cell c = own();
                    for (int i = 0; i < R; ++i) c.slots.push_back(0), c.pos.push_back(ctx - R + i);
                    char ex[160];
                    snprintf(ex, sizeof ex, "mode=prefill rows=%d ctx=%d", R, ctx);
                    measure_tci(b, c, window, ex);
                }
        }
        // a row alone against the same row among decode rows and inside prompt chunks of several sizes (chunk split)
        for (int window : {0, 2048}) {
            b.window = window;
            const MuseAttnArgs a = b.args();
            Cell c = own();
            b.set_table(c, true);
            int bad = 0, checks = 0, skipped = 0;
            const int ctx = 9000;
            MuseAttnPlan pt;
            pt.family = 2;
            std::vector<float> alone, o;
            b.set_rows({5}, {ctx - 1});
            pt.max_pos = ctx - 1;
            b.time(1, [&] { muse_attn_fast(a, b.q, b.gate, b.out, 1, pt); }, alone, 0);
            for (int kind = 0; kind < 2; ++kind)
                for (int n : kind == 0 ? std::vector<int>{2, 8, 64, 128} : std::vector<int>{3, 64, 333, 1024})
                    for (int form : {-1, 0, 1}) {
                        std::vector<int> sl, ps;
                        for (int i = 0; i < n - 1; ++i) sl.push_back(kind == 0 ? i + 6 : 5), ps.push_back(kind == 0 ? ctx - 1 - 97 * i : ctx - n + i);
                        sl.push_back(5), ps.push_back(ctx - 1);
                        b.set_rows(sl, ps);
                        CK(cudaMemcpy(b.q + (size_t) (n - 1) * ROW, b.hq.data(), ROW * 4, cudaMemcpyHostToDevice));
                        CK(cudaMemcpy(b.gate + (size_t) (n - 1) * ROW, b.hg.data(), ROW * 4, cudaMemcpyHostToDevice));
                        MuseAttnPlan p2 = pt;
                        p2.split = form;
                        const double tt = b.time(n, [&] { muse_attn_fast(a, b.q, b.gate, b.out, n, p2); }, o, 0);
                        skipped += tt >= 1e29;
                        CK(cudaMemcpy(b.q + (size_t) (n - 1) * ROW, b.hq.data() + (size_t) (n - 1) * ROW, ROW * 4, cudaMemcpyHostToDevice));
                        CK(cudaMemcpy(b.gate + (size_t) (n - 1) * ROW, b.hg.data() + (size_t) (n - 1) * ROW, ROW * 4, cudaMemcpyHostToDevice));
                        if (tt >= 1e29) {
                            printf("# TCI INVAR window %d: %s %d, form %d not run (the forced form cannot be launched for this step: partials beyond the workspace)\n", window, kind == 0 ? "decode rows" : "prompt chunk of", n, form);
                            continue;
                        }
                        const bool eq = o.size() == (size_t) n * ROW && memcmp(o.data() + (size_t) (n - 1) * ROW, alone.data(), ROW * 4) == 0;
                        ++checks, bad += !eq;
                        if (!eq) printf("TCI INVAR FAIL window %d: alone vs %s %d (form %d)\n", window, kind == 0 ? "as one of decode rows" : "as the last row of a prompt chunk of", n, form);
                    }
            b.fail += bad;
            printf("TCI INVAR window %d: the row alone vs as one of 2 / 8 / 64 / 128 decode rows and as the last row of prompt chunks of 3 / 64 / 333 / 1,024 rows, forms auto / serial / parallel: %d of %d bit-identical (%d combinations not run)\n",
                   window, checks - bad, checks, skipped);
            b.window = 0;
        }
    }
    if (has("agents"))
        for (int B : {10, 16, 32}) {
            if (over()) {
                ++pruned;
                continue;
            }
            // contexts spread over 10,000 .. 48,000; the first 2,432 positions (38 pages) are one shared prefix
            Cell c;
            c.leader.assign(NSEQ, 0);
            for (int s = B; s < NSEQ; ++s) c.leader[(size_t) s] = s;
            c.share_pages = 38;
            for (int i = 0; i < B; ++i) c.slots.push_back(i), c.pos.push_back(10000 + (int) ((long) i * 38000 / (B - 1)) - 1);
            char ex[160];
            snprintf(ex, sizeof ex, "B=%d prefix=2432 ctx=10000..48000", B);
            c.name = ex;
            measure(b, c, "agents", ex, true);
        }
    if (has("invar") && !over()) {
        // A row alone (its own q and gate at row index 0) against the same row inside batches of different composition.
        printf("# invariance: a row computed alone vs inside a batch (same family); every listed form\n");
        struct Compo {
            const char * what;
            Cell c;
        };
        std::vector<Compo> compos;
        compos.push_back({"16 rows, 8K prefix shared by all, suffix 512", decode_cell(16, 8192, 512, 16, 1)});
        compos.push_back({"16 rows, 8K prefix shared by 8 in 2 groups, suffix 512", decode_cell(16, 8192, 512, 8, 2)});
        compos.push_back({"16 rows, private", decode_cell(16, 8192, 512, 0, 1)});
        compos.push_back({"64 rows, 2K prefix shared by 58 in 2 groups, suffix 2,048", decode_cell(64, 2048, 2048, 58, 2)});
        {
            Cell c;     // agent shape: partial pages, contexts of different lengths over one shared prefix of 38 pages
            c.leader.assign(NSEQ, 0);
            for (int s = 10; s < NSEQ; ++s) c.leader[(size_t) s] = s;
            c.share_pages = 38;
            for (int i = 0; i < 10; ++i) c.slots.push_back(i), c.pos.push_back(10000 + i * 4222 - 1);
            compos.push_back({"10 agents, contexts 10,000..48,000, 2,432 positions shared", c});
        }
        {
            Cell c;
            c.leader.resize(NSEQ);
            for (int s = 0; s < NSEQ; ++s) c.leader[(size_t) s] = s;
            for (int i = 0; i < 200; ++i) c.slots.push_back(3), c.pos.push_back(9000 - 200 + i);
            compos.push_back({"prefill chunk of 200 rows of one sequence ending at 8,999", c});
        }
        const MuseAttnArgs a = b.args();
        for (Compo & cp : compos) {
            const Cell & c = cp.c;
            const int T = (int) c.slots.size(), mp = c.max_pos();
            b.set_table(c, true);
            struct Form {
                std::string name;
                SpaRun r;
                int gcap;
            };
            std::vector<Form> forms;
            for (int g : {2, 4}) {
                SpaRun r;
                r.family = kSpaSg, r.hpb_g = 8, r.hpb_s = 4;
                forms.push_back({"sg g" + std::to_string(g), r, g});
                r.family = kSpaFg;
                forms.push_back({"fg g" + std::to_string(g), r, g});
            }
            for (int lo = 0; lo < 2; ++lo)
                for (int serial = 0; serial < 2; ++serial)
                    for (int g : {2, 8}) {
                        SpaRun r;
                        r.family = kSpaTc, r.lo = lo, r.serial = serial, r.nw_s = g == 2 ? 1 : 4, r.async = g == 8;
                        forms.push_back({"tc" + std::to_string(lo) + (serial ? " serial g" : " parallel g") + std::to_string(g) + (r.async ? " cp.async" : ""), r, g});
                    }
            std::vector<std::vector<float>> full(forms.size());
            for (size_t f = 0; f < forms.size(); ++f) {
                SpaPlan plan;
                muse_spa_plan(b.tab.data(), PPS, c.slots.data(), c.pos.data(), T, forms[f].gcap, plan);
                muse_spa_upload(b.dev, plan);
                b.set_rows(c.slots, c.pos);
                b.poison_mp = mp;
                b.time(T, [&] { muse_attn_spa(a, b.q, b.gate, b.out, T, mp, b.dev, forms[f].r); }, full[f], 0);
            }
            int bad = 0, checks = 0, nan = 0;
            for (int r : {0, 1, T / 2, T - 1}) {
                CK(cudaMemcpy(b.q, b.hq.data() + (size_t) r * ROW, ROW * 4, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(b.gate, b.hg.data() + (size_t) r * ROW, ROW * 4, cudaMemcpyHostToDevice));
                const std::vector<int> s1 = {c.slots[(size_t) r]}, p1 = {c.pos[(size_t) r]};
                b.set_rows(s1, p1);
                for (size_t f = 0; f < forms.size(); ++f) {
                    SpaPlan plan;
                    muse_spa_plan(b.tab.data(), PPS, s1.data(), p1.data(), 1, forms[f].gcap, plan);
                    muse_spa_upload(b.dev, plan);
                    std::vector<float> alone;
                    b.poison_mp = p1[0];
                    b.time(1, [&] { muse_attn_spa(a, b.q, b.gate, b.out, 1, p1[0], b.dev, forms[f].r); }, alone, 0);
                    const bool eq = memcmp(alone.data(), full[f].data() + (size_t) r * ROW, ROW * 4) == 0;
                    ++checks, bad += !eq;
                    for (size_t e = 0; e < ROW; ++e) nan += std::isnan(alone[e]);
                    if (!eq) printf("INVAR FAIL %s: row %d, form %s: alone != in the batch\n", cp.what, r, forms[f].name.c_str());
                }
                CK(cudaMemcpy(b.q, b.hq.data(), ROW * 4, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(b.gate, b.hg.data(), ROW * 4, cudaMemcpyHostToDevice));
            }
            b.fail += bad + nan;
            b.poison_mp = -1;
            printf("INVAR %s: 4 rows x %zu forms (sg, fg at 2 / 4 rows per group; tc0, tc1 parallel and serial at 2 / 8 with cp.async): %d of %d bit-identical alone vs in the batch; NaN values %d\n", cp.what,
                   forms.size(), checks - bad, checks, nan);
        }
    }
    printf("# pruned by --max-seconds: %d cells\n", pruned);
    printf("MUSE_ATTN_SPA_BENCH %s  [%.0f s, gpu %s]\n", b.fail ? "FAILED (an identity does not hold)" : "DONE (sg identical to fast, fg identical to flash, tc forms identical among themselves, rows invariant)",
           now() - t_begin, smi().c_str());
    return b.fail ? 1 : 0;
}
