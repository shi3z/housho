// Muse Glimmer positional memory with separate page lifetimes (HOUSHO_MUSE_KV_RING=1, see cuda/muse_model.h and the
// window pool in cuda/kv.h) against clean, uncached executions. GPU: run it through a slot script.
//
//   muse_kv_ring_check model.gguf --ids FILE --out DIR --mode MODE [--layers N] [--ring 0|1] [--window W]
//                      [--many N] [--ops N] [--seed S] [--ctx N] [--pages N]
//   --ids     token ids of a long real prompt (long2675.hf_ids.txt); every token stream is derived from it
//   --out     directory of the clean reference hashes (<name>.hash: one "position hash" line per position)
//   --layers  a model truncated to its first N layers (values are not the model's; layers 0..3 = 3 sliding + 1 full)
//   --fault   negative controls: the engine frees local pages two pages too early (HOUSHO_MUSE_KV_FAULT). The run
//             must FAIL: "counts" by the page accounting, "early" by the page-table check of the step, "stale" (table
//             check off, stale table entries) by NaN from the poisoned pages or by the comparison with the clean run
//   --window  HOUSHO_MUSE_TEST_WINDOW for every model of the run (stress only; 0: the model's 2,048)
//
// A "clean" execution is: a model with the ring OFF and no host tier, one sequence fed from position 0 into an empty
// slot, no fork, no snapshot, no eviction. Every comparison below is of the hash of the bits of all 202,048 logits of
// a position. Any NaN or Inf in any logit read is a failure (freed and unwritten rows are NaN: poison is always on).
//
//   ident    (a) the trunk sequence teacher-forced in mixed chunkings (1,024-row chunks, 1-row steps, 333-row chunks)
//            with the ring off, then in a second model with the ring on: equal at every position. Writes trunk.hash
//            from the ring-off run (it is a clean execution).
//   clean    the clean executions of the sequences the matrix produces (A, B, C, M0 ..): writes <name>.hash
//   matrix   (b, c, d) forks, snapshots, evictions (see the schedule in run_matrix), every position produced compared
//            with the clean hashes; bookkeeping invariants after every operation. --ring 0 runs the same schedule
//            with the single pool.
//   stress   (f) a seeded random schedule of create / advance / fork / snapshot / restore / release / evict / prefetch
//            over 32 slots, with a second model (ring off, no tier) in the same process as the shadow reference: at
//            random checkpoints and at the end a sequence is recomputed from scratch there and every recorded
//            position compared. Invariants after every operation.
//   reuse    pages freed by one agent's trim are allocated to other agents: 6 agents in a local pool that only
//            suffices with reuse, no host tier, every recorded position against clean executions (second model)
//   ctx      one sequence to --ctx positions in 1,024-row chunks, ring off and ring on (--ring 2: both in this process;
//            0 / 1: one, through files): hash of the last row of every chunk; at 2,048 / 8,192 / 32,768 / 65,536
//            positions a fork decodes 8 rows greedily. Bytes held per sequence at each length. --budget S: stop early
//            --state DIR: a run from position 0 saves the sequence's rows there at its end; --from N continues from
//            that file in another process (bytes copied, nothing recomputed), with another --tag for its hashes
//   gen      greedy generation, one row per step, --steps steps from a 600-token prompt, ring off and on: tokens and
//            logits hashes of every step equal
//   cap      (g) one sequence evaluated to --ctx positions, then private copies of it (KvManager::privatize: a GPU
//            copy instead of an evaluation) until the pool is full: sequences that fit, bytes per sequence.
#include "housho/native/cuda/muse_model.h"

#include "muse_test_util.h"

#include <chrono>
#include <map>
#include <random>
#include <set>

using namespace housho::native;
using namespace housho::native::cuda;
using namespace muse_test;

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static std::string smi() {
    std::string out;
    FILE * p = popen("nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader 2>&1", "r");
    if (!p) return "nvidia-smi unavailable";
    char buf[256];
    while (fgets(buf, sizeof(buf), p)) out += buf;
    pclose(p);
    while (!out.empty() && (out.back() == '\n' || out.back() == ' ')) out.pop_back();
    return out;
}

// ---- token streams ---------------------------------------------------------------------------------------------
static std::vector<int32_t> g_pr;      // the prompt: BOS, then text
static int32_t trunk_tok(long i) { return i == 0 ? g_pr[0] : g_pr[(size_t) (1 + (i - 1) % (long) (g_pr.size() - 1))]; }
// the same text read from another place: differs from the trunk (and from other k) at almost every position
static int32_t alt_tok(int k, long i) { return g_pr[(size_t) (1 + (i - 1 + 389L * k) % (long) (g_pr.size() - 1))]; }

struct Plan {
    int W, F1, F2, F3, EXT, NT, MANY_STEPS = 80, many = 4;
    explicit Plan(int w) : W(w), F1(w * 3 / 4 - 36), F2(w * 3 / 2 - 72), F3(w + 202), EXT(w + 152), NT(F2 + 2 * w + 104) {}
    // trunk  the trunk                                   NT
    // A      trunk[0, F1) + alt1                          F1 + EXT + 100
    // B      trunk[0, F2) + alt2                          F2 + EXT
    // C      A[0, F1 + EXT / 2) + alt3                    F1 + EXT / 2 + EXT
    // M<j>   trunk[0, F3) + alt(5 + j)                    F3 + MANY_STEPS
    std::vector<int32_t> tokens(const std::string & name) const {
        std::vector<int32_t> t;
        auto trunk = [&](int n) { for (int i = 0; i < n; ++i) t.push_back(trunk_tok(i)); };
        auto alt = [&](int k, int n) { for (int i = 0; i < n; ++i) t.push_back(alt_tok(k, (long) t.size())); };
        if (name == "trunk") trunk(NT);
        else if (name == "A") trunk(F1), alt(1, EXT + 100);
        else if (name == "B") trunk(F2), alt(2, EXT);
        else if (name == "C") trunk(F1), alt(1, EXT / 2), alt(3, EXT);
        else if (name[0] == 'M') trunk(F3), alt(5 + atoi(name.c_str() + 1), MANY_STEPS);
        else throw std::runtime_error("no sequence " + name);
        return t;
    }
    int from(const std::string & name) const {      // first position that differs from a sequence checked elsewhere
        return name == "trunk" ? 0 : name == "A" ? F1 : name == "B" ? F2 : name == "C" ? F1 + EXT / 2 : F3;
    }
    std::vector<std::string> clean_names() const {
        std::vector<std::string> n = {"A", "B", "C"};
        for (int j = 0; j < many; ++j) n.push_back("M" + std::to_string(j));
        return n;
    }
};

// ---- hashes ----------------------------------------------------------------------------------------------------
struct Rows {
    std::vector<uint64_t> hash;
    std::vector<char> badv;     // per row: a NaN or Inf in it
    long bad = 0;               // such rows
};
static Rows hash_rows(const std::vector<float> & lg, int n, int V) {
    Rows r;
    r.hash.resize((size_t) n);
    std::vector<char> bad((size_t) n, 0);
#pragma omp parallel for num_threads(8)
    for (int i = 0; i < n; ++i) {
        const float * x = &lg[(size_t) i * V];
        r.hash[(size_t) i] = hash_bits(x, (size_t) V);
        float s = 0;
        for (int j = 0; j < V; ++j) s += x[j] * 0.0f;       // NaN iff any element is NaN or Inf
        bad[(size_t) i] = !(s == 0.0f);
    }
    for (char b : bad) r.bad += b;
    r.badv = bad;
    return r;
}

static void write_hashes(const std::string & path, const std::map<int, uint64_t> & h) {
    FILE * f = fopen(path.c_str(), "w");
    if (!f) throw std::runtime_error("cannot write " + path);
    for (const auto & e : h) fprintf(f, "%d %016llx\n", e.first, (unsigned long long) e.second);
    fclose(f);
}
static std::map<int, uint64_t> read_hashes(const std::string & path) {
    std::map<int, uint64_t> h;
    FILE * f = fopen(path.c_str(), "r");
    if (!f) throw std::runtime_error("no clean reference " + path);
    int p;
    unsigned long long v;
    while (fscanf(f, "%d %llx", &p, &v) == 2) h[p] = v;
    fclose(f);
    return h;
}

static std::string g_fault;          // --fault early|stale|counts: negative controls (see MuseGpu, HOUSHO_MUSE_KV_FAULT)
static std::unique_ptr<MuseGpu> make(const Gguf & g, EngineOptions o, int ring, int window, bool check) {
    setenv("HOUSHO_MUSE_KV_RING", ring ? "1" : "0", 1);
    setenv("HOUSHO_MUSE_KV_CHECK", check && g_fault != "stale" ? "1" : "0", 1);
    if (!g_fault.empty() && ring) setenv("HOUSHO_MUSE_KV_FAULT", g_fault == "counts" ? "early" : g_fault.c_str(), 1);
    else unsetenv("HOUSHO_MUSE_KV_FAULT");
    if (window > 0) setenv("HOUSHO_MUSE_TEST_WINDOW", std::to_string(window).c_str(), 1);
    else unsetenv("HOUSHO_MUSE_TEST_WINDOW");
    o.kv_poison = true;
    auto m = std::make_unique<MuseGpu>(g, o);
    if (m->kv_ring() != (ring != 0)) throw std::runtime_error("the model did not take the ring setting");
    return m;
}

static void print_usage(const char * label, const MuseGpu & m) {
    const MuseKvUsage u = m.kv_usage();
    printf("%s: ring %s; global pool %d pages of %zu B (free %d, pending %d, referenced %d); local pool %d pages of %zu B (free %d, pending %d, referenced %d); "
           "trim: %ld references dropped, %ld pages freed, %ld of them allocated again (%ld to another sequence); copies on write %ld + %ld; GPU bytes in use %zu\n",
           label, u.ring ? "on" : "off", u.pages_total[0], u.page_bytes[0], u.pages_free[0], u.pages_pending[0], u.pages_referenced[0], u.pages_total[1], u.page_bytes[1],
           u.pages_free[1], u.pages_pending[1], u.pages_referenced[1], u.trim_refs_dropped, u.trim_pages_freed, u.trim_pages_reused, u.trim_pages_reused_by_other, u.copies_on_write[0], u.copies_on_write[1], u.gpu_bytes_in_use());
    fflush(stdout);
}

// Bookkeeping invariants, from outside: KvManager::check() of both pools (no page free and referenced, reference
// counts = owners, users = resident owners, no GPU page lost: free + pending + held = pool; window pool: every slot
// holds exactly the pages that reach into its window), then the page count of every slot against its length.
static bool g_no_counts = false;     // --fault: the page counts are wrong on purpose; let the other detectors show it
struct Inv {
    long checks = 0;
    void operator()(const MuseGpu & m, int n_slots, const char * after) {
        ++checks;
        try {
            m.kv_check();
        } catch (const std::exception & e) {
            throw std::runtime_error(std::string("after ") + after + ": " + e.what());
        }
        if (g_no_counts) return;
        const MuseKvUsage u = m.kv_usage();
        const int W = u.window;
        long sum[2] = {0, 0};
        for (int s = 0; s < n_slots; ++s) {
            const int n = m.position(s), all = (n + 63) / 64;
            const int want_g = all, want_l = u.ring ? all - std::max(0, n - (W - 1)) / 64 : 0;
            if (m.kv_slot_pages(s, 0) != want_g || m.kv_slot_pages(s, 1) != want_l)
                throw std::runtime_error(std::string("after ") + after + ": slot " + std::to_string(s) + " at length " + std::to_string(n) + " holds " + std::to_string(m.kv_slot_pages(s, 0)) +
                                         " global and " + std::to_string(m.kv_slot_pages(s, 1)) + " local pages, expected " + std::to_string(want_g) + " and " + std::to_string(want_l));
            sum[0] += want_g, sum[1] += want_l;
        }
        for (int i = 0; i < 2; ++i) {
            if (u.pages_referenced[i] > sum[i] || (sum[i] > 0 && u.pages_referenced[i] == 0))
                throw std::runtime_error(std::string("after ") + after + ": pool " + std::to_string(i) + " has " + std::to_string(u.pages_referenced[i]) + " referenced pages, the slots hold " + std::to_string(sum[i]));
            if (u.pages_free[i] + u.pages_pending[i] > u.pages_total[i]) throw std::runtime_error(std::string("after ") + after + ": more free pages than the pool has");
        }
    }
};

// ---- matrix ----------------------------------------------------------------------------------------------------
struct Matrix {
    MuseGpu & m;
    const Plan & pl;
    int n_slots, V;
    std::map<std::string, std::vector<int32_t>> toks;
    std::map<std::string, std::map<int, uint64_t>> ref;
    Inv inv;
    long compared = 0, differ = 0, bad_rows = 0, missing = 0;
    std::map<std::string, std::pair<long, long>> per_case;      // label -> (compared, failed)
    std::vector<float> lg;
    std::vector<int32_t> am;

    void note(const std::string & label, const std::string & seq, int pos, uint64_t h, bool bad) {
        auto & pc = per_case[label];
        ++pc.first, ++compared;
        const auto & r = ref.at(seq);
        const auto it = r.find(pos);
        bool fail = bad;
        if (it == r.end()) ++missing, fail = true;
        else if (it->second != h) {
            if (differ < 10) printf("  DIFFERENT: %s, sequence %s position %d: %016llx, clean %016llx\n", label.c_str(), seq.c_str(), pos, (unsigned long long) h, (unsigned long long) it->second);
            ++differ, fail = true;
        }
        if (bad) {
            if (bad_rows < 10) printf("  NaN/Inf: %s, sequence %s position %d\n", label.c_str(), seq.c_str(), pos);
            ++bad_rows;
        }
        pc.second += fail;
    }
    // slot continues sequence `seq` by n tokens, `chunk` per step; every position is compared
    void adv(const std::string & label, int slot, const std::string & seq, int n, int chunk) {
        const std::vector<int32_t> & t = toks.at(seq);
        const double t0 = now();
        for (int done = 0; done < n;) {
            const int at = m.position(slot), c = std::min(chunk, n - done);
            if (at + c > (int) t.size()) throw std::runtime_error("sequence " + seq + " is too short for " + label);
            m.decode(std::vector<int32_t>(t.begin() + at, t.begin() + at + c), std::vector<int>((size_t) c, slot), {}, &am, &lg);
            const Rows r = hash_rows(lg, c, V);
            for (int i = 0; i < c; ++i) note(label, seq, at + i, r.hash[(size_t) i], r.badv[(size_t) i] != 0);
            inv(m, n_slots, label.c_str());
            done += c;
        }
        printf("  %-58s slot %2d %-5s -> %5d  (%d rows, chunk %d, %.1f s) %s\n", label.c_str(), slot, seq.c_str(), m.position(slot), n, chunk, now() - t0,
               per_case[label].second ? "FAILED" : "ok");
        fflush(stdout);
    }
    void op(const char * what) { inv(m, n_slots, what); }
    void fork(int a, int b) { m.fork(a, b), op("fork"); }
    void release(int s) { m.release(s), op("release"); }
    void evict(int s) { m.evict(s), op("evict"); }
    void prefetch(int s) { m.prefetch(s), op("prefetch"); }
};

static int run_matrix(const Gguf & g, const Plan & pl, const std::string & out, int n_layers, int ring) {
    EngineOptions o;
    o.max_tokens = 1024, o.max_outputs = 1024, o.n_slots = 32, o.max_positions = ((pl.NT + 1023) / 1024 + 1) * 1024;
    o.kv_pages = 700, o.kv_host_pages = 500, o.n_layers = n_layers;
    setenv("HOUSHO_MUSE_KV_VERBOSE", "1", 1);
    auto mp = make(g, o, ring, 0, true);
    MuseGpu & m = *mp;
    printf("matrix: ring %s, window %d, F1 %d F2 %d F3 %d EXT %d NT %d; host tier %s; loaded in %.1f s\n%s", ring ? "ON" : "off", pl.W, pl.F1, pl.F2, pl.F3, pl.EXT, pl.NT,
           m.kv_tiered() ? "on" : "off", m.load_seconds, m.vram().table().c_str());
    Matrix x{m, pl, o.n_slots, m.n_vocab()};
    for (const std::string & n : pl.clean_names()) x.toks[n] = pl.tokens(n), x.ref[n] = read_hashes(out + "/" + n + ".hash");
    x.toks["trunk"] = pl.tokens("trunk"), x.ref["trunk"] = read_hashes(out + "/trunk.hash");
    enum { P = 0, S1, S2, S3, C1, C2, G, R1, R2, R3, R4, K0 };
    const int F1 = pl.F1, F2 = pl.F2, F3 = pl.F3, EXT = pl.EXT, NT = pl.NT;
    const int h = EXT / 2;

    printf("-- 1. trunk to F1 = %d (the window is not full); snapshot S1 and a live child C1\n", F1);
    x.adv("trunk (parent)", P, "trunk", F1, 1024);
    x.fork(P, S1), x.fork(P, C1);
    x.adv("b: fork before the window fills, child first", C1, "A", h / 2, 1024);
    x.adv("trunk (parent)", P, "trunk", F3 - F1, 1024);
    x.fork(P, S3);
    x.adv("b: fork before the window fills, child", C1, "A", h - h / 2, 333);
    x.fork(C1, G);
    printf("-- 2. trunk to F2 = %d (trimming has begun); snapshot S2 and a live child C2\n", F2);
    x.adv("trunk (parent)", P, "trunk", F2 - F3, 1024);
    x.fork(P, S2), x.fork(P, C2);
    print_usage("  usage", m);
    printf("-- 3. parent and children advance by different amounts; evictions of idle sequences and of forks with shared pages\n");
    x.evict(C2);                                    // its pages are shared with the resident parent: they stay
    x.adv("trunk (parent)", P, "trunk", 700, 1024);
    x.adv("d: evicted fork returns (pages shared with a resident)", C2, "B", h, 1024);
    x.evict(P), x.evict(C2), x.evict(S2);           // every owner of the shared pages is off the GPU now
    m.synchronize();
    x.op("synchronize");
    x.adv("b: fork of a fork", G, "C", h, 1024);
    x.adv("b: fork before the window fills, child", C1, "A", EXT + 100 - h, 1024);
    x.release(C1);                                  // the parent of G goes first
    x.adv("b: fork of a fork, its parent released", G, "C", EXT - h, 1024);
    x.adv("d: evicted fork returns (all owners were evicted)", C2, "B", EXT - h, 1024);
    x.prefetch(P);
    x.adv("d: evicted parent returns (prefetch)", P, "trunk", 300, 1024);
    x.adv("trunk (parent), 1-row steps", P, "trunk", 24, 1);
    x.evict(P);
    x.adv("d: evicted parent returns (decode restores it)", P, "trunk", 1024, 1024);
    x.release(C2);                                  // a child goes first
    x.release(G);
    x.adv("b: parent after its children were released", P, "trunk", NT - m.position(P), 1024);
    print_usage("  usage", m);
    printf("-- 4. snapshots: the original is %d beyond S1 and %d beyond S2\n", NT - F1, NT - F2);
    x.fork(S2, R2);                                 // S2 is on the host: so is its copy until it steps
    x.adv("c: restore of an evicted snapshot taken after trimming began", R2, "B", EXT, 1024);
    x.fork(S1, R1);
    x.adv("c: restore of a snapshot taken before the window filled", R1, "A", 600, 1024);
    x.release(P);                                   // the original goes; snapshots and restored sequences live on
    x.evict(S1);
    m.synchronize();
    x.fork(S1, R4);
    x.adv("c: restore of an evicted snapshot (before trimming)", R4, "A", 300, 100);
    x.release(S1);                                  // snapshot deleted while R1 and R4 live
    x.adv("c: restored sequence after its snapshot was deleted", R4, "A", EXT + 100 - 300, 1024);
    x.adv("c: restored sequence after its snapshot was deleted", R1, "A", 200, 1);
    x.fork(S2, R3);
    x.evict(R3), x.prefetch(R3);
    x.adv("c: second restore of S2, evicted and prefetched", R3, "B", 40, 1);
    x.adv("c: second restore of S2, evicted and prefetched", R3, "B", 560, 1024);
    x.release(R2), x.release(S2), x.release(R1);
    x.adv("c: restored sequence after its snapshot was deleted", R3, "B", 200, 64);
    x.release(R3), x.release(R4);
    printf("-- 5. %d forks of S3 (length %d), %d distinct continuations, one row each per step\n", 16, F3, pl.many);
    for (int j = 0; j < 16; ++j) x.fork(S3, K0 + j);
    {
        std::vector<int> live;
        for (int j = 0; j < 16; ++j) live.push_back(j);
        const std::string label = "b: 16 forks of one parent";
        const double t0 = now();
        for (int st = 0; st < pl.MANY_STEPS; ++st) {
            if (st == pl.MANY_STEPS / 4) x.release(S3);                  // their common source goes
            if (st == pl.MANY_STEPS / 2) {
                for (int j = 0; j < 4; ++j) x.release(K0 + j);
                live.erase(live.begin(), live.begin() + 4);
                for (int j = 4; j < 8; ++j) x.evict(K0 + j);             // back in the same step below
            }
            std::vector<int32_t> t;
            std::vector<int> sl;
            for (int j : live) t.push_back(x.toks.at("M" + std::to_string(j % pl.many))[(size_t) (F3 + st)]), sl.push_back(K0 + j);
            m.decode(t, sl, {}, &x.am, &x.lg);
            const Rows r = hash_rows(x.lg, (int) live.size(), x.V);
            for (size_t i = 0; i < live.size(); ++i) x.note(label, "M" + std::to_string(live[i] % pl.many), F3 + st, r.hash[i], r.badv[i] != 0);
            x.op("many forks step");
        }
        printf("  %-58s %d steps (%.1f s) %s\n", label.c_str(), pl.MANY_STEPS, now() - t0, x.per_case[label].second ? "FAILED" : "ok");
        print_usage("  usage", m);
        for (int j : live) x.release(K0 + j);
    }
    m.synchronize();
    const MuseKvUsage u = m.kv_usage();
    const bool leak = u.pages_referenced[0] != 0 || u.pages_referenced[1] != 0 || u.pages_free[0] + u.pages_pending[0] != u.pages_total[0] ||
                      (u.ring && u.pages_free[1] + u.pages_pending[1] != u.pages_total[1]);
    print_usage("after everything was released", m);
    const KvTierStats & ts = m.kv_tier();
    printf("tiers: %ld evictions, %ld restores, %ld pages to the host, %ld to the GPU, %ld kept (shared with a resident), %ld dropped; host pages in use %d\n", ts.evictions, ts.restores,
           ts.pages_to_host, ts.pages_to_gpu, ts.pages_kept, ts.pages_dropped, ts.host_pages_in_use);
    printf("\ncase                                                         positions   failed\n");
    for (const auto & e : x.per_case) printf("  %-58s %9ld %8ld\n", e.first.c_str(), e.second.first, e.second.second);
    printf("MATRIX ring=%d layers=%d: %ld positions compared with clean executions, %ld different, %ld without a reference, %ld rows with NaN/Inf; %ld invariant checks; pages leaked: %s\n",
           ring, n_layers, x.compared, x.differ, x.missing, x.bad_rows, x.inv.checks, leak ? "YES" : "no");
    return (x.differ || x.missing || x.bad_rows || leak) ? 1 : 0;
}

// ---- stress ----------------------------------------------------------------------------------------------------
static int run_stress(const Gguf & g, int n_layers, int ring, int window, int ops, unsigned seed, int pages) {
    const int W = window > 0 ? window : 2048;
    const int N = 32, max_len = W * 3 + 100, big = std::min(1024, W + W / 4);
    EngineOptions o;
    o.max_tokens = big, o.max_outputs = 64, o.n_slots = N, o.max_positions = ((max_len + big) / 64 + 2) * 64, o.n_layers = n_layers;
    // small pools: sequences are pushed to the host by allocation pressure all the time
    o.kv_pages = pages > 0 ? pages : (int) (10.0 * max_len / 64), o.kv_host_pages = o.kv_pages * 4;
    setenv("HOUSHO_MUSE_KV_VERBOSE", "1", 1);
    auto xp = make(g, o, ring, window, true);
    EngineOptions ro;
    ro.max_tokens = 1024, ro.max_outputs = 1024, ro.n_slots = 2, ro.max_positions = o.max_positions, ro.kv_pages = o.max_positions / 64 + 4, ro.n_layers = n_layers;
    auto rp = make(g, ro, 0, window, false);
    MuseGpu & x = *xp, & r = *rp;
    const int V = x.n_vocab();
    printf("stress: ring %s, window %d, %d layers, %d slots, %d operations, seed %u; pool %d pages (+ host %d); longest sequence %d\n", ring ? "ON" : "off", W, n_layers, N, ops, seed,
           o.kv_pages, o.kv_host_pages, max_len);
    print_usage("start", x);
    struct Seq {
        int kind = 0;       // 0 free, 1 live, 2 snapshot
        std::vector<int32_t> t;
        std::map<int, uint64_t> rec;        // position -> hash of its logits as the cache side produced them
    };
    std::vector<Seq> q((size_t) N);
    std::mt19937 rng(seed);
    auto rnd = [&](int n) { return (int) (rng() % (unsigned) n); };
    auto rtok = [&]() { return g_pr[(size_t) (1 + rnd((int) g_pr.size() - 1))]; };
    Inv inv;
    long n_op[10] = {0}, verified = 0, differ = 0, bad_rows = 0, checkpoints = 0, rows = 0, skipped = 0;
    const char * op_name[10] = {"create", "advance", "fork", "snapshot", "restore", "release", "evict", "prefetch", "checkpoint", "advance (several sequences in a step)"};
    std::vector<float> lg;
    std::vector<int32_t> am;
    auto pick = [&](int kind) {     // a random slot of that kind (-1: none); kind 3: live or snapshot
        std::vector<int> c;
        for (int s = 0; s < N; ++s)
            if (kind == 3 ? q[(size_t) s].kind != 0 : q[(size_t) s].kind == kind) c.push_back(s);
        return c.empty() ? -1 : c[(size_t) rnd((int) c.size())];
    };
    auto checkpoint = [&](int s) {
        Seq & e = q[(size_t) s];
        if (e.rec.empty()) return;
        ++checkpoints;
        const int n = (int) e.t.size();
        std::vector<uint64_t> got;
        for (int at = 0; at < n; at += 1024) {
            const int c = std::min(1024, n - at);
            std::vector<char> want((size_t) c, 0);
            int nw = 0;
            for (int i = 0; i < c; ++i)
                if (e.rec.count(at + i)) want[(size_t) i] = 1, ++nw;
            r.decode(std::vector<int32_t>(e.t.begin() + at, e.t.begin() + at + c), std::vector<int>((size_t) c, 0), want, &am, &lg);
            const Rows h = hash_rows(lg, nw, V);
            bad_rows += h.bad;
            got.insert(got.end(), h.hash.begin(), h.hash.end());
        }
        r.release(0);
        size_t k = 0;
        for (const auto & rc : e.rec) {
            ++verified;
            if (got[k++] != rc.second) {
                if (differ < 10) printf("  DIFFERENT: slot %d (length %d) position %d: cache side %016llx, clean %016llx\n", s, n, rc.first, (unsigned long long) rc.second, (unsigned long long) got[k - 1]);
                ++differ;
            }
        }
        e.rec.clear();
    };
    auto drop = [&](int s) {
        x.release(s);
        q[(size_t) s] = Seq();
    };
    // one step: runs[i] = (slot, tokens to append)
    auto step = [&](std::vector<std::pair<int, int>> runs) {
        for (int tries = 0;; ++tries) {
            std::vector<int> sl, nn;
            for (auto & e : runs) sl.push_back(e.first), nn.push_back(e.second);
            if (x.kv_step_fits(sl, nn)) break;
            // the pools cannot hold the step even after evicting everybody else: a sequence outside the step goes
            std::set<int> in(sl.begin(), sl.end());
            std::vector<int> c;
            for (int s = 0; s < N; ++s)
                if (q[(size_t) s].kind != 0 && !in.count(s)) c.push_back(s);
            if (c.empty() || tries > 64) {
                ++skipped;
                return;
            }
            const int v = c[(size_t) rnd((int) c.size())];
            checkpoint(v);
            drop(v);
            inv(x, N, "release under pressure");
        }
        std::vector<int32_t> t;
        std::vector<int> sl;
        std::vector<char> want;
        std::vector<int> last_pos;
        for (auto & e : runs) {
            Seq & s = q[(size_t) e.first];
            for (int i = 0; i < e.second; ++i) {
                const int32_t tk = s.t.empty() ? g_pr[0] : rtok();
                s.t.push_back(tk), t.push_back(tk), sl.push_back(e.first);
                // outputs: the last row of the run and, sometimes, another one (max_outputs is 64)
                want.push_back(i + 1 == e.second || (last_pos.size() < 40 && rnd(97) == 0));
                if (want.back()) last_pos.push_back(e.first * 100000 + (int) s.t.size() - 1);
            }
        }
        x.decode(t, sl, want, &am, &lg);
        rows += (long) t.size();
        const Rows h = hash_rows(lg, (int) last_pos.size(), V);
        bad_rows += h.bad;
        for (size_t i = 0; i < last_pos.size(); ++i) q[(size_t) (last_pos[i] / 100000)].rec[last_pos[i] % 100000] = h.hash[i];
    };
    auto chunk_len = [&](int have) {
        const int k = rnd(100);
        int n = k < 62 ? 1 + rnd(8) : k < 88 ? 9 + rnd(std::max(1, W / 2 - 8)) : W / 2 + rnd(std::max(1, big - W / 2));
        return std::max(1, std::min(n, max_len - have));
    };
    const double t0 = now();
    for (int it = 0; it < ops; ++it) {
        const int k = rnd(100);
        int what = -1;
        const int n_used = N - (int) std::count_if(q.begin(), q.end(), [](const Seq & s) { return s.kind == 0; });
        const int free_slot = pick(0);
        if (n_used < 6 || (k < 6 && free_slot >= 0)) {
            what = 0;
            if (free_slot >= 0) {
                q[(size_t) free_slot].kind = 1;
                step({{free_slot, std::min(big, 1 + rnd(W + W / 2))}});
                if (q[(size_t) free_slot].t.empty()) q[(size_t) free_slot].kind = 0;       // the step was skipped
            }
        } else if (k < 50) {
            what = 1;
            std::vector<std::pair<int, int>> runs;
            std::set<int> in;
            const int n_seq = rnd(4) == 0 ? 2 + rnd(5) : 1;
            int total = 0;
            for (int j = 0; j < n_seq; ++j) {
                const int s = pick(1);
                if (s < 0 || in.count(s) || (int) q[(size_t) s].t.size() >= max_len) continue;
                const int n = std::min(chunk_len((int) q[(size_t) s].t.size()), big - total);
                if (n <= 0) break;
                in.insert(s), runs.push_back({s, n}), total += n;
            }
            if (runs.size() > 1) what = 9;
            if (!runs.empty()) step(runs);
        } else if (k < 60) {
            what = 2;
            const int s = pick(1);
            if (s >= 0 && free_slot >= 0) x.fork(s, free_slot), q[(size_t) free_slot] = q[(size_t) s];
        } else if (k < 66) {
            what = 3;
            const int s = pick(1);
            if (s >= 0 && free_slot >= 0) x.fork(s, free_slot), q[(size_t) free_slot] = q[(size_t) s], q[(size_t) free_slot].kind = 2;
        } else if (k < 73) {
            what = 4;
            const int s = pick(2);
            if (s >= 0 && free_slot >= 0) x.fork(s, free_slot), q[(size_t) free_slot] = q[(size_t) s], q[(size_t) free_slot].kind = 1;
        } else if (k < 81) {
            what = 5;
            int s = pick(3);
            // long sequences go first, so that the others can grow
            for (int c = 0; c < N; ++c)
                if (q[(size_t) c].kind == 1 && (int) q[(size_t) c].t.size() >= max_len) s = c;
            if (s >= 0) {
                if (rnd(3) == 0) checkpoint(s);
                drop(s);
            }
        } else if (k < 89) {
            what = 6;
            const int s = pick(3);
            if (s >= 0) x.evict(s);
            if (rnd(4) == 0) x.synchronize();
        } else if (k < 95) {
            what = 7;
            const int s = pick(3);
            if (s >= 0) {
                if (rnd(2)) x.prefetch(s);
                else x.prefetch_if_free(s);
            }
        } else {
            what = 8;
            const int s = pick(3);
            if (s >= 0) checkpoint(s);
        }
        ++n_op[what];
        inv(x, N, op_name[what]);
        if ((it + 1) % std::max(1, ops / 10) == 0) {
            printf("  %d operations, %ld rows, %ld positions verified at %ld checkpoints, %ld different, %.0f s\n", it + 1, rows, verified, checkpoints, differ, now() - t0);
            print_usage("   ", x);
        }
        if (differ > 20) break;
    }
    for (int s = 0; s < N; ++s)
        if (q[(size_t) s].kind != 0) checkpoint(s);        // everything recorded and still alive is verified
    print_usage("end, before the release", x);
    for (int s = 0; s < N; ++s)
        if (q[(size_t) s].kind != 0) drop(s);
    inv(x, N, "final release");
    x.synchronize();
    const MuseKvUsage u = x.kv_usage();
    const bool leak = u.pages_referenced[0] != 0 || u.pages_referenced[1] != 0 || u.pages_free[0] + u.pages_pending[0] != u.pages_total[0] ||
                      (u.ring && u.pages_free[1] + u.pages_pending[1] != u.pages_total[1]);
    print_usage("end", x);
    const KvTierStats & ts = x.kv_tier();
    printf("operations:");
    for (int i = 0; i < 10; ++i) printf(" %s %ld;", op_name[i], n_op[i]);
    printf("\ntiers: %ld evictions (%ld by allocation pressure), %ld restores, %ld pages to the host, %ld to the GPU, %ld kept, %ld dropped; steps skipped for lack of room %ld\n", ts.evictions,
           ts.auto_evictions, ts.restores, ts.pages_to_host, ts.pages_to_gpu, ts.pages_kept, ts.pages_dropped, skipped);
    printf("STRESS ring=%d window=%d layers=%d seed=%u: %d operations, %ld rows, %ld checkpoints (clean recomputations), %ld positions verified, %ld different, %ld rows with NaN/Inf; "
           "%ld invariant checks; pages leaked: %s; %.0f s\n",
           ring, W, n_layers, seed, ops, rows, checkpoints, verified, differ, bad_rows, inv.checks, leak ? "YES" : "no", now() - t0);
    return (differ || bad_rows || leak) ? 1 : 0;
}

// ---- reuse: pages freed by one agent's trim go to other agents --------------------------------------------------
// 6 agents with different tokens advance in turns (256-row steps, and steps with one row of each) to more than three
// windows each, in a local pool WITHOUT a host tier that holds their windows and one step and nothing more: the run can
// only complete if pages freed by trims are allocated again. Every recorded position is then compared with a clean
// execution of the agent's tokens (second model, ring off).
static int run_reuse(const Gguf & g, int n_layers) {
    const int A = 6, W = 2048, target = 3 * W + 300, lps = (W - 1 + 63) / 64 + 1;
    EngineOptions o;
    o.max_tokens = 256, o.max_outputs = 64, o.n_slots = A, o.max_positions = ((target + 600) / 64 + 1) * 64, o.kv_pages = 400, o.n_layers = n_layers;
    const int local_pages = A * lps + 256 / 64 + A;
    setenv("HOUSHO_MUSE_KV_LOCAL_PAGES", std::to_string(local_pages).c_str(), 1);
    setenv("HOUSHO_MUSE_KV_GLOBAL_PAGES", std::to_string(A * (o.max_positions / 64 + 1)).c_str(), 1);
    setenv("HOUSHO_MUSE_KV_VERBOSE", "1", 1);
    auto xp = make(g, o, 1, 0, true);
    unsetenv("HOUSHO_MUSE_KV_LOCAL_PAGES"), unsetenv("HOUSHO_MUSE_KV_GLOBAL_PAGES");
    EngineOptions ro;
    ro.max_tokens = 1024, ro.max_outputs = 1024, ro.n_slots = 2, ro.max_positions = o.max_positions, ro.kv_pages = o.max_positions / 64 + 4, ro.n_layers = n_layers;
    auto rp = make(g, ro, 0, 0, false);
    MuseGpu & x = *xp, & r = *rp;
    const int V = x.n_vocab();
    std::vector<std::vector<int32_t>> t((size_t) A);
    std::vector<std::map<int, uint64_t>> rec((size_t) A);
    std::vector<float> lg;
    std::vector<int32_t> am;
    Inv inv;
    long bad = 0, rows = 0;
    const double t0 = now();
    auto tok = [&](int a) { return t[(size_t) a].empty() ? g_pr[0] : alt_tok(a + 1, (long) t[(size_t) a].size()); };
    for (int round = 0; (int) t[0].size() < target; ++round) {
        for (int a = 0; a < A; ++a) {
            std::vector<int32_t> tk;
            std::vector<char> want;
            std::vector<int> ps;
            for (int i = 0; i < 256; ++i) {
                tk.push_back(tok(a)), t[(size_t) a].push_back(tk.back());
                want.push_back(i % 16 == 15);
                if (want.back()) ps.push_back((int) t[(size_t) a].size() - 1);
            }
            x.decode(tk, std::vector<int>(256, a), want, &am, &lg);
            const Rows h = hash_rows(lg, (int) ps.size(), V);
            bad += h.bad, rows += 256;
            for (size_t i = 0; i < ps.size(); ++i) rec[(size_t) a][ps[i]] = h.hash[i];
            inv(x, A, "reuse step");
        }
        if (round % 4 == 3)
            for (int k = 0; k < 8; ++k) {       // one row of every agent in a step
                std::vector<int32_t> tk;
                std::vector<int> sl;
                for (int a = 0; a < A; ++a) tk.push_back(tok(a)), t[(size_t) a].push_back(tk.back()), sl.push_back(a);
                x.decode(tk, sl, {}, &am, &lg);
                const Rows h = hash_rows(lg, A, V);
                bad += h.bad, rows += A;
                for (int a = 0; a < A; ++a) rec[(size_t) a][(int) t[(size_t) a].size() - 1] = h.hash[(size_t) a];
                inv(x, A, "reuse step");
            }
    }
    const MuseKvUsage u = x.kv_usage();
    print_usage("reuse, end", x);
    long verified = 0, differ = 0;
    for (int a = 0; a < A; ++a) {
        const int n = (int) t[(size_t) a].size();
        std::vector<uint64_t> got;
        for (int at = 0; at < n; at += 1024) {
            const int c = std::min(1024, n - at);
            std::vector<char> want((size_t) c, 0);
            int nw = 0;
            for (int i = 0; i < c; ++i)
                if (rec[(size_t) a].count(at + i)) want[(size_t) i] = 1, ++nw;
            r.decode(std::vector<int32_t>(t[(size_t) a].begin() + at, t[(size_t) a].begin() + at + c), std::vector<int>((size_t) c, 0), want, &am, &lg);
            const Rows h = hash_rows(lg, nw, V);
            bad += h.bad;
            got.insert(got.end(), h.hash.begin(), h.hash.end());
        }
        r.release(0);
        size_t k = 0;
        for (const auto & e : rec[(size_t) a]) ++verified, differ += got[k++] != e.second;
    }
    const long ever = (long) A * ((t[0].size() + 63) / 64);
    printf("REUSE layers=%d: %d agents to %zu positions each (%ld rows) in a local pool of %d pages without a host tier (their page lists needed %ld pages over the run); trims freed %ld pages, "
           "%ld of them were allocated again, %ld by another agent than the one that freed them; %ld positions compared with clean executions, %ld different, %ld rows with NaN/Inf; "
           "%ld invariant checks; %.0f s\n",
           n_layers, A, t[0].size(), rows, u.pages_total[1], ever, u.trim_pages_freed, u.trim_pages_reused, u.trim_pages_reused_by_other, verified, differ, bad, inv.checks, now() - t0);
    return (differ || bad || u.trim_pages_reused_by_other == 0 || ever <= u.pages_total[1]) ? 1 : 0;
}

// ---- labelled hash files: runs of the two modes in different processes are compared through them ----------------
struct Trace {
    std::vector<std::pair<std::string, std::pair<uint64_t, int32_t>>> rows;     // label -> (hash of the logits, greedy token)
    std::string path;
    FILE * f = nullptr;
    void open(const std::string & p) { path = p, f = fopen(p.c_str(), "w"); if (!f) throw std::runtime_error("cannot write " + p); }
    void add(const std::string & label, uint64_t h, int32_t tok) {
        rows.push_back({label, {h, tok}});
        if (f) fprintf(f, "%s %016llx %d\n", label.c_str(), (unsigned long long) h, tok), fflush(f);
    }
    static Trace read(const std::string & p) {
        Trace t;
        FILE * f = fopen(p.c_str(), "r");
        if (!f) return t;
        char l[64];
        unsigned long long h;
        int tok;
        while (fscanf(f, "%63s %llx %d", l, &h, &tok) == 3) t.rows.push_back({l, {h, tok}});
        fclose(f);
        return t;
    }
};
// Labels both traces have, in order: how many agree in hash and in token.
static int compare_traces(const char * what, const Trace & a, const Trace & b) {
    std::map<std::string, std::pair<uint64_t, int32_t>> mb(b.rows.begin(), b.rows.end());
    long common = 0, same_h = 0, same_t = 0;
    std::string first, last;
    for (const auto & e : a.rows) {
        const auto it = mb.find(e.first);
        if (it == mb.end()) continue;
        ++common, last = e.first;
        same_h += it->second.first == e.second.first, same_t += it->second.second == e.second.second;
        if (it->second.first != e.second.first && first.empty()) first = e.first;
    }
    printf("%s: ring off %zu entries, ring on %zu entries, %ld in both (last: %s): logits hashes equal %ld / %ld, greedy tokens equal %ld / %ld%s\n", what, a.rows.size(), b.rows.size(), common,
           last.c_str(), same_h, common, same_t, common, first.empty() ? "" : (", first difference at " + first).c_str());
    return common > 0 && same_h == common && same_t == common ? 0 : 1;
}

// One sequence in 1,024-row chunks to `ctx` positions (the last row of every chunk is hashed); at 2,048, 8,192, 32,768
// and 65,536 positions a fork of it decodes 8 rows greedily, one per step, and is released. Stops before `budget` s.
// from > 0: the sequence starts from the state saved by a run that ended at `from` positions (kv_save: bytes copied).
static void run_ctx_one(const Gguf & g, int n_layers, int ring, int ctx, double budget, Trace & tr, int from, const std::string & state) {
    EngineOptions o;
    o.max_tokens = 1024, o.max_outputs = 1, o.n_slots = 2, o.max_positions = ctx + 1024, o.kv_pages = ctx / 64 + 80, o.n_layers = n_layers;
    setenv("HOUSHO_MUSE_KV_VERBOSE", "1", 1);
    const double t0 = now();
    auto mp = make(g, o, ring, 0, true);
    MuseGpu & m = *mp;
    const int V = m.n_vocab();
    printf("ctx: ring %s, %d layers, to %d positions; loaded in %.1f s\n%s", ring ? "ON" : "off", n_layers, ctx, m.load_seconds, m.vram().table().c_str());
    std::vector<float> lg;
    std::vector<int32_t> am;
    std::vector<char> want(1024, 0);
    want.back() = 1;
    double last_dt = 0;
    long bad = 0;
    if (from > 0) {
        m.kv_load(0, state);
        m.kv_check();
        if (m.position(0) != from) throw std::runtime_error("the saved state is at " + std::to_string(m.position(0)) + " positions, not " + std::to_string(from));
        printf("  continuing from %d positions (state read from %s)\n", from, state.c_str());
    }
    for (int at = from; at < ctx; at += 1024) {
        if (now() - t0 + last_dt * 1.15 + 5 > budget) {
            printf("  STOPPED at %d positions: the time budget of %.0f s would be exceeded\n", at, budget);
            break;
        }
        const double c0 = now();
        std::vector<int32_t> t;
        for (int i = 0; i < 1024; ++i) t.push_back(trunk_tok(at + i));
        m.decode(t, std::vector<int>(1024, 0), want, &am, &lg);
        Rows h = hash_rows(lg, 1, V);
        bad += h.bad;
        tr.add("c" + std::to_string(at + 1024), h.hash[0], am[0]);
        last_dt = now() - c0;
        const int n = at + 1024;
        if (n == 2048 || n == 8192 || n == 32768 || n == 65536) {
            m.kv_check();
            m.fork(0, 1);
            int32_t tk = am[0];
            const double s0 = now();
            for (int i = 0; i < 8; ++i) {
                m.decode({tk}, {1}, {}, &am, &lg);
                h = hash_rows(lg, 1, V);
                bad += h.bad;
                tr.add("f" + std::to_string(n) + "_" + std::to_string(i), h.hash[0], am[0]);
                tk = am[0];
            }
            const double step_ms = (now() - s0) * 1000 / 8;
            m.release(1);
            m.kv_check();
            printf("  %6d positions: last chunk %.2f s, 1-row step %.1f ms; the sequence holds %d global + %d local pages = %zu B (%.0f B per position); GPU %s\n", n, last_dt, step_ms,
                   m.kv_slot_pages(0, 0), m.kv_slot_pages(0, 1), m.kv_slot_bytes(0), (double) m.kv_slot_bytes(0) / n, smi().c_str());
            fflush(stdout);
        }
    }
    print_usage("  usage", m);
    if (!state.empty() && from == 0) {
        m.kv_save(0, state);
        printf("  state at %d positions written to %s\n", m.position(0), state.c_str());
    }
    printf("  ring %s: %zu entries, rows with NaN/Inf %ld, %.0f s\n", ring ? "ON" : "off", tr.rows.size(), bad, now() - t0);
    if (bad) tr.add("NAN", 0, -1);      // makes the comparison fail
}

// Continuous greedy generation, one row per step, from a 600-token prompt.
static void run_gen_one(const Gguf & g, int n_layers, int ring, int steps, Trace & tr) {
    EngineOptions o;
    o.max_tokens = 1024, o.max_outputs = 1, o.n_slots = 1, o.max_positions = ((600 + steps) / 64 + 2) * 64, o.kv_pages = o.max_positions / 64 + 20, o.n_layers = n_layers;
    setenv("HOUSHO_MUSE_KV_VERBOSE", "1", 1);
    auto mp = make(g, o, ring, 0, true);
    MuseGpu & m = *mp;
    const int V = m.n_vocab();
    std::vector<float> lg;
    std::vector<int32_t> am, t;
    std::vector<char> want(600, 0);
    want.back() = 1;
    for (int i = 0; i < 600; ++i) t.push_back(trunk_tok(i));
    m.decode(t, std::vector<int>(600, 0), want, &am, &lg);
    long bad = 0;
    int32_t tk = am[0];
    const double t0 = now();
    for (int i = 0; i < steps; ++i) {
        m.decode({tk}, {0}, {}, &am, &lg);
        const Rows h = hash_rows(lg, 1, V);
        bad += h.bad;
        tr.add("g" + std::to_string(600 + i), h.hash[0], am[0]);
        tk = am[0];
        if ((i + 1) % 1000 == 0) printf("  ring %s: %d steps, length %d, %.1f ms per step so far\n", ring ? "ON" : "off", i + 1, m.position(0), (now() - t0) * 1000 / (i + 1)), fflush(stdout);
    }
    m.kv_check();
    printf("gen: ring %s, %d layers: %d greedy 1-row steps from position 600 to %d (the window boundary of the first position passes 2,048 x k: %d crossings of a multiple of the window); "
           "%.1f ms per step; rows with NaN/Inf %ld; GPU %s\n",
           ring ? "ON" : "off", n_layers, steps, m.position(0), m.position(0) / 2048, (now() - t0) * 1000 / steps, bad, smi().c_str());
    print_usage("  usage", m);
    if (bad) tr.add("NAN", 0, -1);
}

int main(int argc, char ** argv) {
    if (argc < 2) return 2;
    setvbuf(stdout, nullptr, _IOLBF, 0);
    std::string ids_path, out, mode;
    int n_layers = -1, ring = 1, window = 0, many = 4, ops = 2000, ctx = 8192, pages = 0, steps = 6000;
    double budget = 1e9;
    std::string tag = "run", state_dir;
    int from = 0;
    unsigned seed = 1;
    for (int a = 2; a < argc; ++a) {
        const std::string s = argv[a];
        auto val = [&]() { return a + 1 < argc ? argv[++a] : ""; };
        if (s == "--ids") ids_path = val();
        else if (s == "--out") out = val();
        else if (s == "--mode") mode = val();
        else if (s == "--layers") n_layers = atoi(val());
        else if (s == "--ring") ring = atoi(val());
        else if (s == "--window") window = atoi(val());
        else if (s == "--many") many = atoi(val());
        else if (s == "--ops") ops = atoi(val());
        else if (s == "--seed") seed = (unsigned) atoi(val());
        else if (s == "--ctx") ctx = atoi(val());
        else if (s == "--pages") pages = atoi(val());
        else if (s == "--steps") steps = atoi(val());
        else if (s == "--budget") budget = atof(val());
        else if (s == "--tag") tag = val();
        else if (s == "--from") from = atoi(val());
        else if (s == "--state") state_dir = val();
        else if (s == "--fault") g_fault = val(), g_no_counts = g_fault != "counts";
        else return 2;
    }
    int rc = 1;
    try {
        g_pr = read_ids(ids_path);
        if (g_pr.size() < 1000) throw std::runtime_error("--ids: a long prompt is needed");
        Gguf g(argv[1]);
        printf("muse_kv_ring_check --mode %s --layers %d; GPU before: %s (temperature, clock, memory used)\n", mode.c_str(), n_layers, smi().c_str());
        Plan pl(2048);
        pl.many = many;
        if (mode == "ident") {
            // (count, chunk): crosses the window in 1,024-row chunks, in 1-row steps and in 333-row chunks
            const std::vector<std::pair<int, int>> sched = {{4096, 1024}, {130, 1}, {999, 333}, {pl.NT - 5225, 1024}, {70, 1}};
            std::vector<int32_t> t;
            for (int i = 0; i < pl.NT + 70; ++i) t.push_back(trunk_tok(i));
            std::vector<uint64_t> h[2];
            long bad[2] = {0, 0};
            for (int rg = 0; rg < 2; ++rg) {
                EngineOptions o;
                o.max_tokens = 1024, o.max_outputs = 1024, o.n_slots = 2, o.max_positions = 8192, o.kv_pages = 160, o.n_layers = n_layers;
                setenv("HOUSHO_MUSE_KV_VERBOSE", "1", 1);
                auto m = make(g, o, rg, 0, true);
                const int V = m->n_vocab();
                std::vector<float> lg;
                std::vector<int32_t> am;
                Inv inv;
                const double t0 = now();
                int at = 0;
                for (const auto & sc : sched)
                    for (int done = 0; done < sc.first;) {
                        const int c = std::min(sc.second, sc.first - done);
                        m->decode(std::vector<int32_t>(t.begin() + at, t.begin() + at + c), std::vector<int>((size_t) c, 0), {}, &am, &lg);
                        const Rows r = hash_rows(lg, c, V);
                        bad[rg] += r.bad;
                        h[rg].insert(h[rg].end(), r.hash.begin(), r.hash.end());
                        inv(*m, 2, "decode");
                        at += c, done += c;
                    }
                printf("ring %s: %d positions in %.1f s; slot 0 holds %d global and %d local pages = %zu B; rows with NaN/Inf %ld\n", rg ? "ON " : "off", at, now() - t0, m->kv_slot_pages(0, 0),
                       m->kv_slot_pages(0, 1), m->kv_slot_bytes(0), bad[rg]);
                print_usage("  usage", *m);
                printf("  GPU: %s\n", smi().c_str());
            }
            std::map<int, uint64_t> hm;
            long same = 0;
            int first = -1;
            for (size_t i = 0; i < h[0].size(); ++i) {
                hm[(int) i] = h[0][i];
                if (h[0][i] == h[1][i]) ++same;
                else if (first < 0) first = (int) i;
            }
            if (!out.empty()) write_hashes(out + "/trunk.hash", hm);
            printf("IDENT layers=%d: %ld / %zu positions bit-identical between ring off and ring on (all 202,048 logits each)%s; rows with NaN/Inf %ld + %ld\n", n_layers, same, h[0].size(),
                   first < 0 ? "" : (", first difference at " + std::to_string(first)).c_str(), bad[0], bad[1]);
            rc = (same == (long) h[0].size() && !bad[0] && !bad[1]) ? 0 : 1;
        } else if (mode == "clean") {
            EngineOptions o;
            o.max_tokens = 1024, o.max_outputs = 1024, o.n_slots = 2, o.max_positions = 8192, o.kv_pages = 160, o.n_layers = n_layers;
            auto m = make(g, o, 0, 0, false);
            const int V = m->n_vocab();
            std::vector<float> lg;
            std::vector<int32_t> am;
            long bad = 0, n_rows = 0;
            const double t0 = now();
            for (const std::string & name : pl.clean_names()) {
                const std::vector<int32_t> t = pl.tokens(name);
                const int from = pl.from(name), n = (int) t.size();
                std::map<int, uint64_t> hm;
                // chunks end at `from`: the outputs of a step are then all of its rows or none but the last
                for (int at = 0; at < n;) {
                    const int c = std::min(1024, (at < from ? from : n) - at);
                    std::vector<char> want((size_t) c, at >= from);
                    want.back() = 1;
                    m->decode(std::vector<int32_t>(t.begin() + at, t.begin() + at + c), std::vector<int>((size_t) c, 0), want, &am, &lg);
                    if (at >= from) {
                        const Rows r = hash_rows(lg, c, V);
                        bad += r.bad;
                        for (int i = 0; i < c; ++i) hm[at + i] = r.hash[(size_t) i];
                    }
                    at += c, n_rows += c;
                }
                m->release(0);
                write_hashes(out + "/" + name + ".hash", hm);
                printf("clean %-4s %5d tokens, hashes of positions %d .. %d written (%.0f s so far)\n", name.c_str(), n, from, n - 1, now() - t0);
            }
            printf("CLEAN layers=%d: %zu sequences, %ld rows, rows with NaN/Inf %ld\n", n_layers, pl.clean_names().size(), n_rows, bad);
            rc = bad ? 1 : 0;
        } else if (mode == "matrix") {
            rc = run_matrix(g, pl, out, n_layers, ring);
        } else if (mode == "stress") {
            rc = run_stress(g, n_layers, ring, window, ops, seed, pages);
        } else if (mode == "reuse") {
            rc = run_reuse(g, n_layers);
        } else if (mode == "ctx" || mode == "gen") {
            // --ring 0 | 1: this mode only, written to <out>/<mode>_<tag>_ring<r>.txt and compared with the other mode's
            // file when it is there; --ring 2: both in this process
            Trace tr[2];
            for (int rg = 0; rg < 2; ++rg) {
                const std::string path = out + "/" + mode + "_" + tag + "_ring" + std::to_string(rg) + ".txt";
                if (ring == 2 || ring == rg) {
                    tr[rg].open(path);
                    if (mode == "ctx") run_ctx_one(g, n_layers, rg, ctx, budget, tr[rg], from, state_dir.empty() ? "" : state_dir + "/ctx_state_ring" + std::to_string(rg) + ".bin");
                    else run_gen_one(g, n_layers, rg, steps, tr[rg]);
                } else {
                    tr[rg] = Trace::read(path);
                }
            }
            if (tr[0].rows.empty() || tr[1].rows.empty()) {
                printf("%s layers=%d tag=%s: ring %d written; the other mode's file is not there yet, nothing compared\n", mode == "ctx" ? "CTX" : "GEN", n_layers, tag.c_str(), ring);
                rc = 0;
            } else {
                rc = compare_traces((std::string(mode == "ctx" ? "CTX" : "GEN") + " layers=" + std::to_string(n_layers) + " tag=" + tag).c_str(), tr[0], tr[1]);
            }
        } else if (mode == "cap") {
            // pool: `pages` pages of all 52 planes (default 19,400 = 61.6 GiB: what the 80 GiB card has left beside the
            // weights and 2 GiB of workspace); the ring splits it for sequences of --ctx positions
            const int kv_pages = pages > 0 ? pages : 19400, n_slots = ctx <= 2048 ? 760 : 420;
            EngineOptions o;
            o.max_tokens = 1024, o.max_outputs = 1, o.n_slots = n_slots, o.max_positions = ctx, o.kv_pages = kv_pages, o.n_layers = n_layers;
            setenv("HOUSHO_MUSE_KV_VERBOSE", "1", 1);
            setenv("HOUSHO_KV_POISON", "0", 1);
            setenv("HOUSHO_MUSE_KV_RING", ring ? "1" : "0", 1);
            setenv("HOUSHO_MUSE_KV_CHECK", "0", 1);
            MuseGpu m(g, o);
            std::vector<int32_t> am;
            std::vector<char> want(1024, 0);
            want.back() = 1;
            const double t0 = now();
            for (int at = 0; at < ctx; at += 1024) {
                std::vector<int32_t> t;
                for (int i = 0; i < 1024; ++i) t.push_back(trunk_tok(at + i));
                m.decode(t, std::vector<int>(1024, 0), want, &am);
            }
            m.synchronize();
            const double dt = now() - t0;
            const MuseKvUsage u1 = m.kv_usage();
            const size_t one = m.kv_slot_bytes(0), pool = (size_t) u1.pages_total[0] * u1.page_bytes[0] + (size_t) u1.pages_total[1] * u1.page_bytes[1];
            printf("one sequence of %d positions (evaluated in %.0f s, %d layers): %d global + %d local pages = %zu B (%.1f B per position); pool %zu B\n", ctx, dt, n_layers, m.kv_slot_pages(0, 0),
                   m.kv_slot_pages(0, 1), one, (double) one / ctx, pool);
            print_usage("  usage", m);
            int n = 1;
            try {
                for (int s = 1; s < n_slots; ++s) {
                    m.fork(0, s);
                    m.kv_privatize(s);      // throws when a pool is full
                    ++n;
                }
            } catch (const std::exception & e) {
                printf("  copy %d stopped: %s\n", n + 1, e.what());
            }
            m.synchronize();
            const MuseKvUsage u = m.kv_usage();
            printf("CAP ring=%d ctx=%d: %d sequences with private pages fit in a pool of %.2f GiB (%d pages of 52 planes); measured %zu B per sequence (%.3f MiB per 1,000 positions); "
                   "GPU bytes in use at the end %zu; arithmetic: non-ring %zu B, ring %zu B per sequence\n",
                   ring, ctx, n, pool / 1073741824.0, kv_pages, one, (double) one / ctx * 1000 / 1048576.0, u.gpu_bytes_in_use(), (size_t) ctx * 53248,
                   (size_t) ctx * 13312 + (size_t) std::min(ctx, 2048) * 39936);
            print_usage("  usage", m);
            rc = 0;
        } else {
            return 2;
        }
        printf("GPU after: %s\n", smi().c_str());
    } catch (const std::exception & e) {
        printf("muse_kv_ring_check: EXCEPTION: %s\n", e.what());
        return 1;
    }
    printf("\nMUSE_KV_RING_CHECK %s %s\n", mode.c_str(), rc ? "FAILED" : "ok");
    return rc;
}
