// Cooperative multi-agent workload (benchmarks/coop/README.md, PROTOCOL.md): N workers with DIFFERENT assignments
// over the same common material of a public repository.
//
//   coop_bench <model.gguf> --material material.txt --assignments assignments.json
//              --cells arm:L:N[,arm:L:N...]      arm = independent | fork | auto, L = common context tokens, N = workers
//              [--max-tokens 1024] [--reasoning low|medium|high|xhigh] [--chunk 1024] [--out-dir DIR] [--deadline S]
// One model load; every cell runs on a scheduler of its own (nothing parked or held carries over).
//
// Arms (the common part is the same L tokens in all of them: system turn + the start of the user turn + material):
//   independent  every worker starts alone: its assignment first, then the material it fetched; nothing to share.
//   fork         PRELOAD AND FORK: a parent context evaluates the common part once; every worker is a fork of it
//                (Scheduler::create(parent): page tables only, copy on write) and receives its assignment.
//   auto         no parent: every worker submits common part + assignment and declares the common part as its
//                prefix (GenParams::cache_prefix); with HOUSHO_PREFIX_WAIT=1 the scheduler evaluates it once.
// Sampling: the model file's official values (Engine::default_sampling), a seed per worker, the same in every arm.
// Scoring (fixed before any run): the worker's visible answer, all whitespace removed, contains the expected
// declaration, all whitespace removed; a worker that does not end its turn inside --max-tokens fails.

#include "housho/chat_format.h"
#include "housho/engine.h"
#include "housho/scheduler.h"
#ifdef HOUSHO_COOP_MOCK
#include "housho/engine_mock.h"
#endif

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <future>
#include <sstream>
#include <string>
#include <vector>

using namespace housho;
using json = nlohmann::json;
using Clock = std::chrono::steady_clock;

static double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }
static std::string slurp(const std::string & p) { std::ifstream f(p); std::stringstream s; s << f.rdbuf(); return s.str(); }
static std::string squeeze(const std::string & s) { std::string o; for (char c : s) if (!isspace((unsigned char) c)) o += c; return o; }
static double mean(const std::vector<double> & v) { double s = 0; for (double x : v) s += x; return v.empty() ? 0 : s / (double) v.size(); }
static double pct(std::vector<double> v, double p) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, (size_t) (p * (double) (v.size() - 1) + 0.5))];
}

struct Cell { std::string arm; int L = 0, N = 0, P = 0; };
static bool g_greedy = false;                 // --greedy: temperature 0 (identity checks only, never for the workload numbers)
// Three-level cell (arms hier, flat3, uncached3, auto3; cell arm:2048:N:0): level 1 = the 2,048-token common part
// ("system" level: system turn, structure, API index), level 2 = the next 8,192 tokens of material ("project"),
// level 3 = 4,096 tokens of material per group ("work group"; 2 groups, the workers split evenly), then the assignment.
static const int kH2 = 8192, kH3 = 4096, kGroups = 2;
static bool hier_arm(const std::string & a) { return a == "hier" || a == "flat3" || a == "uncached3" || a == "auto3"; }
static uint64_t fnv(const std::vector<Token> & t) { uint64_t h = 1469598103934665603ull; for (Token x : t) h = (h ^ (uint64_t) (uint32_t) x) * 1099511628211ull; return h; }

static int run_cell(Engine & eng, const std::string & material, const json & as, const std::string & arm, int L, int N, int P, int max_tokens, int chunk, const std::string & reasoning,
                    double deadline, const std::string & out_path);

int main(int argc, char ** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s <model.gguf> --material F --assignments F --cells arm:L:N,... (arm: independent|fork|auto)\n", argv[0]); return 2; }
    std::string material_path, assign_path, out_dir, reasoning;
    std::vector<Cell> cells;
    int max_tokens = 1024, chunk = 1024;
    double deadline = 1500;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        auto val = [&] { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "--material") material_path = val();
        else if (a == "--assignments") assign_path = val();
        else if (a == "--cells") {
            std::stringstream ss(val());
            std::string one;
            while (std::getline(ss, one, ',')) {
                Cell c;
                const size_t p1 = one.find(':'), p2 = one.rfind(':');
                if (p1 == std::string::npos || p2 == p1) { std::fprintf(stderr, "bad cell %s\n", one.c_str()); return 2; }
                c.arm = one.substr(0, p1);
                std::vector<int> v;
                std::stringstream nums(one.substr(p1 + 1));
                std::string num;
                while (std::getline(nums, num, ':')) v.push_back(atoi(num.c_str()));
                if (v.size() < 2) { std::fprintf(stderr, "bad cell %s\n", one.c_str()); return 2; }
                c.L = v[0], c.N = v[1], c.P = v.size() > 2 ? v[2] : 0;        // P: tokens of private context of each worker (0: none)
                if (c.arm != "independent" && c.arm != "unaware" && c.arm != "fork" && c.arm != "auto" && !hier_arm(c.arm)) { std::fprintf(stderr, "unknown arm %s\n", c.arm.c_str()); return 2; }
                cells.push_back(c);
            }
        }
        else if (a == "--greedy") g_greedy = true;
        else if (a == "--max-tokens") max_tokens = atoi(val());
        else if (a == "--reasoning") reasoning = val();
        else if (a == "--chunk") chunk = atoi(val());
        else if (a == "--out-dir") out_dir = val();
        else if (a == "--deadline") deadline = atof(val());
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    if (cells.empty()) { std::fprintf(stderr, "no cells\n"); return 2; }
    const std::string material = slurp(material_path);
    const json aj = json::parse(slurp(assign_path), nullptr, false);
    if (material.empty() || aj.is_discarded() || !aj.contains("assignments")) { std::fprintf(stderr, "cannot read the material or the assignments\n"); return 2; }
    const json & as = aj["assignments"];
    int N_max = 0, L_max = 0;
    for (const Cell & c : cells) N_max = std::max(N_max, c.N), L_max = std::max(L_max, c.L + c.P + (hier_arm(c.arm) ? kH2 + kH3 : 0));
    if (N_max > (int) as.size()) { std::fprintf(stderr, "only %zu assignments\n", as.size()); return 2; }

    EngineConfig ec;
    ec.kv_unified = false, ec.quiet = true, ec.model_path = argv[1];
    ec.n_seq_max = N_max + 12;
    ec.n_ctx = ec.n_seq_max * (L_max + max_tokens + 1024);
#ifdef HOUSHO_COOP_MOCK
    setenv("HOUSHO_MOCK_STEP_MS", "1", 1);
    ec.n_batch = chunk;
#endif
    Engine eng(ec);
#ifdef HOUSHO_COOP_MOCK
    // scripted engine (function check of the driver only): answers with the index line of the function asked about
    mock::set_script([material](const std::string & prompt) {
        mock::Reply r;
        const size_t q = prompt.rfind("Your part: the function `");
        if (q != std::string::npos) {
            const size_t b = q + 25, e = prompt.find('`', b);
            const std::string name = prompt.substr(b, e - b);
            const size_t at = material.find(" " + name + "(");
            if (at != std::string::npos) {
                const size_t ls = material.rfind('\n', at) + 1, le = material.find('\n', at);
                r.text = " to=user<|message|>" + material.substr(ls, le - ls);
            }
        }
        r.end = "";
        return r;
    });
#endif
    int rc = 0;
    for (const Cell & c : cells) {
        const std::string out = out_dir.empty() ? std::string() : out_dir + "/coop_" + c.arm + "_L" + std::to_string(c.L) + "_N" + std::to_string(c.N) + "_P" + std::to_string(c.P) + ".json";
        rc |= run_cell(eng, material, as, c.arm, c.L, c.N, c.P, max_tokens, chunk, reasoning, deadline, out);
        std::fflush(stdout);
    }
    return rc;
}

static int run_cell(Engine & eng, const std::string & material, const json & as, const std::string & arm, int L, int N, int P, int max_tokens, int chunk, const std::string & reasoning,
                    double deadline, const std::string & out_path) {
    const ChatFormat & fmt = eng.chat();
    ChatSystem sys;
    sys.instructions = "You are one of several workers on the same repository. Each worker has its own part. Answer only your part, briefly.";
    sys.reasoning = reasoning;
    sys.current_date = "2026-12-25";                             // fixed: the same tokens in every run
    const std::vector<Token> sys_toks = eng.tokenize(fmt.system_message(sys));
    const std::vector<Token> open_fork = eng.tokenize(fmt.user_open() + fmt.user_text("# Common material\n"));
    std::vector<Token> mat = eng.tokenize(fmt.user_text(material));
    // the common part is exactly L tokens: system turn + opening + material cut to what is left
    const int n_mat = L - (int) sys_toks.size() - (int) open_fork.size();
    if (n_mat <= 0 || n_mat > (int) mat.size()) { std::fprintf(stderr, "common length %d does not fit the material (%zu tokens)\n", L, mat.size()); return 2; }
    // Private context of worker k: P tokens of the material from behind every common context (token 33,000 on), a
    // different excerpt for every worker (start moved by a fixed stride; excerpts overlap when P is large).
    const size_t priv0 = 33000, priv_stride = mat.size() > priv0 + 2048 + 64 ? (mat.size() - priv0 - 2048) / 64 : 0;
    if (P > 0 && (P > 2048 || priv_stride == 0)) { std::fprintf(stderr, "private context %d: the material is too short (%zu tokens)\n", P, mat.size()); return 2; }
    const bool h = hier_arm(arm);
    std::vector<Token> S2, S3[kGroups];
    if (h) {
        if (L != 2048 || P != 0 || mat.size() < 32000 || N % kGroups) { std::fprintf(stderr, "three-level cell: use arm:2048:N:0 with N even\n"); return 2; }
        S2.assign(mat.begin() + n_mat, mat.begin() + n_mat + kH2);
        for (int g = 0; g < kGroups; ++g) S3[g].assign(mat.begin() + 16000 + (long) g * 8000, mat.begin() + 16000 + (long) g * 8000 + kH3);
    }
    auto priv_text = [&, all = mat](int k) {
        if (P <= 0) return std::string();
        const std::vector<Token> t(all.begin() + (long) (priv0 + (size_t) k * priv_stride), all.begin() + (long) (priv0 + (size_t) k * priv_stride) + P);
        return "# Private notes of worker " + std::to_string(k + 1) + " (only this worker has them)\n" + eng.detokenize(t, false) + "\n\n";
    };
    mat.resize((size_t) n_mat);
    const std::string mat_text = eng.detokenize(mat, false);
    for (int k = 0; k < N; ++k) {
        if (mat_text.find(as[(size_t) k]["expect"].get<std::string>()) == std::string::npos) {
            std::fprintf(stderr, "assignment %d: its declaration is not inside a common context of %d tokens\n", k, L);
            return 2;
        }
    }
    std::vector<Token> common = sys_toks;
    common.insert(common.end(), open_fork.begin(), open_fork.end());
    common.insert(common.end(), mat.begin(), mat.end());

    SchedConfig sc;
    sc.prefill_chunk = chunk;
    Scheduler sched(eng, sc);
    const Engine::Sampling smp = eng.default_sampling();
    auto params = [&](int k) {
        GenParams g;
        g.max_tokens = max_tokens;
        g.temperature = g_greedy ? 0.0f : smp.temperature, g.top_p = smp.top_p, g.top_k = smp.top_k;
        g.seed = (uint64_t) (k + 1) * 7919;
        return g;
    };
    std::vector<CtxId> ctx((size_t) N);
    std::vector<std::shared_future<GenResult>> fut((size_t) N);
    const Stats st0 = sched.stats();
    const int64_t free0 = eng.kv_free_positions();
    const auto t0 = Clock::now();
    double preload_s = 0;
    CtxId parent = -1;
    if (arm == "fork") {
        parent = sched.create();
        GenParams g;
        g.max_tokens = 0;
        const GenResult r = sched.generate(parent, common, g).get();
        if (r.reason == StopReason::Error) { std::printf("COOP arm %s common %d children %d private %d: ERROR, preload failed: %s\n", arm.c_str(), L, N, P, r.error.c_str()); return 1; }
        preload_s = since(t0);
    }
    std::vector<CtxId> extra;                                    // contexts of the levels (three-level cell)
    CtxId lead[kGroups] = {-1, -1};
    long inherited = arm == "fork" ? L : 0;                      // tokens of a worker's context that are not in the prompt it submits
    auto level = [&](CtxId c, const std::vector<Token> & toks) {
        GenParams g;
        g.max_tokens = 0;
        return sched.generate(c, toks, g);
    };
    if (arm == "flat3") {                                        // one shared level: system + project; the group material is each worker's own
        parent = sched.create();
        std::vector<Token> two = common;
        two.insert(two.end(), S2.begin(), S2.end());
        if (level(parent, two).get().reason == StopReason::Error) { std::printf("COOP arm %s: ERROR, preload failed\n", arm.c_str()); return 1; }
        preload_s = since(t0), inherited = (long) two.size();
    }
    if (arm == "hier") {                                         // system -> project -> group: a fork of a fork of a fork
        const CtxId root0 = sched.create();
        bool bad = level(root0, common).get().reason == StopReason::Error;
        const CtxId root1 = sched.create(root0);
        bad = bad || level(root1, S2).get().reason == StopReason::Error;
        std::shared_future<GenResult> lf[kGroups];
        for (int g = 0; g < kGroups; ++g) lead[g] = sched.create(root1), lf[g] = level(lead[g], S3[g]);
        for (int g = 0; g < kGroups; ++g) bad = bad || lf[g].get().reason == StopReason::Error;
        if (bad) { std::printf("COOP arm %s: ERROR, preload failed\n", arm.c_str()); return 1; }
        extra = {lead[0], lead[1], root1, root0};
        preload_s = since(t0), inherited = (long) common.size() + kH2 + kH3;
    }
    for (int k = 0; k < N; ++k) {
        const std::string q = as[(size_t) k]["question"].get<std::string>();
        std::vector<Token> prompt;
        GenParams g = params(k);
        if (h) {
            const int grp = k * kGroups / N;
            const std::vector<Token> tail = eng.tokenize(fmt.user_text("\n\n# Assignment\n" + q) + fmt.user_close() + fmt.generation_prompt(reasoning));
            if (arm == "hier") {
                ctx[(size_t) k] = sched.create(lead[grp]);
                prompt = tail;
            } else if (arm == "flat3") {
                ctx[(size_t) k] = sched.create(parent);
                prompt = S3[grp];
                prompt.insert(prompt.end(), tail.begin(), tail.end());
            } else {                                             // uncached3, auto3: the same token sequence, submitted whole
                ctx[(size_t) k] = sched.create();
                prompt = common;
                prompt.insert(prompt.end(), S2.begin(), S2.end());
                prompt.insert(prompt.end(), S3[grp].begin(), S3[grp].end());
                if (arm == "auto3") g.cache_prefix = (int) prompt.size();
                prompt.insert(prompt.end(), tail.begin(), tail.end());
            }
        } else if (arm == "unaware") {
            // prefix-unaware layout: the worker has its assignment first and fetches the material itself, the material
            // follows it. A DIFFERENT prompt from the other arms (other replies, other token counts): not comparable
            // per assignment, kept for the layout audit only.
            ctx[(size_t) k] = sched.create();
            prompt = sys_toks;
            const std::vector<Token> head = eng.tokenize(fmt.user_open() + fmt.user_text("# Assignment\n" + q + "\n\n" + priv_text(k) + "# Common material\n"));
            prompt.insert(prompt.end(), head.begin(), head.end());
            prompt.insert(prompt.end(), mat.begin(), mat.end());
            const std::vector<Token> tail = eng.tokenize(fmt.user_close() + fmt.generation_prompt(reasoning));
            prompt.insert(prompt.end(), tail.begin(), tail.end());
        } else {
            const std::vector<Token> tail = eng.tokenize(fmt.user_text("\n\n" + priv_text(k) + "# Assignment\n" + q) + fmt.user_close() + fmt.generation_prompt(reasoning));
            if (arm == "fork") {
                ctx[(size_t) k] = sched.create(parent);
                prompt = tail;
            } else {
                // independent and auto submit exactly the token sequence a fork worker holds (same text, same order,
                // same seed); independent declares no prefix, so nothing is parked or reused
                ctx[(size_t) k] = sched.create();
                prompt = common;
                prompt.insert(prompt.end(), tail.begin(), tail.end());
                if (arm == "auto") g.cache_prefix = (int) common.size();
            }
        }
        fut[(size_t) k] = sched.generate(ctx[(size_t) k], prompt, g);
    }
    std::vector<double> ttft, done_at, done_own;
    uint64_t replies_hash = 1469598103934665603ull;
    const double pre = arm == "fork" || arm == "flat3" || arm == "hier" ? preload_s : 0.0;
    int completed = 0, success = 0, errors = 0;
    long generated = 0, prompt_cached = 0, prompt_submitted = 0;
    bool hung = false;
    json per = json::array();
    for (int k = 0; k < N; ++k) {
        if (fut[(size_t) k].wait_for(std::chrono::duration<double>(std::max(0.0, deadline - since(t0)))) != std::future_status::ready) { hung = true; break; }
        const GenResult r = fut[(size_t) k].get();
        const ParsedTurn t = fmt.parse_turn(r.tokens);
        const bool ended = r.reason == StopReason::Eog || r.reason == StopReason::StopToken;
        const bool ok = ended && squeeze(t.visible).find(squeeze(as[(size_t) k]["expect"].get<std::string>())) != std::string::npos;
        completed += ended, success += ok, errors += r.reason == StopReason::Error;
        if (r.reason == StopReason::Error && errors == 1) std::printf("COOP arm %s common %d children %d private %d: ERROR of worker %d: %s\n", arm.c_str(), L, N, P, k, r.error.c_str());
        generated += (long) r.tokens.size(), prompt_cached += r.n_prompt_cached, prompt_submitted += r.n_prompt;
        ttft.push_back(r.ttft + pre);                                // from the start of the run, the preload included
        done_at.push_back(r.t_total + pre);                          // start of the cell -> this assignment complete
        done_own.push_back(r.t_total - r.t_queue);                   // the worker's first pass -> its assignment complete
        replies_hash = (replies_hash ^ fnv(r.tokens)) * 1099511628211ull;
        per.push_back({{"id", k}, {"reason", to_string(r.reason)}, {"tokens", r.tokens.size()}, {"reasoning_tokens", t.reasoning_tokens}, {"visible_tokens", t.visible_tokens},
                       {"success", ok}, {"ttft_s", ttft.back()}, {"done_s", done_at.back()}, {"own_s", done_own.back()}, {"reply_hash", std::to_string(fnv(r.tokens))}, {"visible", t.visible.substr(0, 400)}});
    }
    const double wall = since(t0);
    if (hung) { for (int k = 0; k < N; ++k) sched.cancel(ctx[(size_t) k]); std::printf("COOP arm %s common %d children %d: HUNG after %.0f s\n", arm.c_str(), L, N, wall); return 1; }
    const Stats st = sched.stats();
    const std::string mem = eng.memory_report();                 // every worker still holds its context here
    const int64_t used = free0 - eng.kv_free_positions();
    const uint64_t rows = st.prefill_tokens - st0.prefill_tokens;
    // how often the common material was evaluated, and the rows beyond once: what an engine that computes common
    // work once does not evaluate (independent: every worker evaluates it, by construction of the arm)
    const double common_evals = h ? -1.0 : arm == "independent" || arm == "unaware" ? (double) N : arm == "fork" ? 1.0 : ((double) rows - (double) (prompt_submitted - (long) N * L)) / (double) L;
    const uint64_t repeated = (uint64_t) std::max(0.0, (common_evals - 1.0) * (double) L + 0.5);
    // Logical against physical (never mixed): physical prefill = rows the GPU evaluated; logical prefill = prompt
    // tokens the workers have in their contexts, the shared ones included. Decode: logical = physical (no
    // same-state forward sharing exists). Rates over the wall time of the cell.
    const long logical_prompt = prompt_submitted + (long) N * inherited;
    json out = {{"arm", arm}, {"common_tokens", L}, {"children", N}, {"private_tokens", P},
                {"physical_prefill_tok_s", (double) rows / wall}, {"logical_prefill_tok_s", (double) logical_prompt / wall}, {"logical_prompt_tokens", logical_prompt},
                {"physical_decode_tok_s", (double) generated / wall}, {"logical_decode_tok_s", (double) generated / wall},
                {"dedup_ratio", logical_prompt > 0 ? 1.0 - (double) rows / (double) logical_prompt : 0.0}, {"max_tokens", max_tokens}, {"reasoning", reasoning.empty() ? "default" : reasoning},
                {"prompt_rows_evaluated", rows}, {"prompt_rows_served_by_snapshot", st.cached_tokens - st0.cached_tokens}, {"prompt_tokens_submitted", prompt_submitted},
                {"common_evaluations", common_evals}, {"repeated_rows", repeated},
                {"greedy", g_greedy}, {"replies_hash", std::to_string(replies_hash)},
                {"done_mean_s", mean(done_at)}, {"done_p50_s", pct(done_at, 0.5)}, {"done_p95_s", pct(done_at, 0.95)},
                {"own_mean_s", mean(done_own)}, {"own_p50_s", pct(done_own, 0.5)}, {"own_p95_s", pct(done_own, 0.95)},
                {"preload_s", preload_s}, {"all_started_s", pct(ttft, 1.0)}, {"ttft_p50_s", pct(ttft, 0.5)}, {"ttft_p95_s", pct(ttft, 0.95)}, {"ttft_max_s", pct(ttft, 1.0)},
                {"layout", arm == "unaware" ? "assignment_first" : "assignment_last"}, {"driver", "v20"},
                {"generated_per_completed", (double) generated / std::max(1, completed)}, {"prompt_rows_per_completed", (double) rows / std::max(1, completed)},
                {"work_rows_per_completed", (double) (rows + (uint64_t) generated) / std::max(1, completed)},      // rows the GPU evaluated: prompt + generated
                {"wall_ms_per_work_row", 1000.0 * wall / (double) std::max<uint64_t>(1, rows + (uint64_t) generated)},
                {"wall_s", wall}, {"generated", generated}, {"tok_s_wall", (double) generated / wall}, {"completed", completed}, {"success", success}, {"errors", errors},
                {"wall_s_per_completed", completed ? wall / completed : 0.0}, {"wall_s_per_success", success ? wall / success : 0.0},
                {"kv_positions_used", used}, {"prefix_waits", st.prefix_waits}, {"prefix_wait_hits", st.prefix_wait_hits}, {"snapshot_hits", st.snapshot_hits},
                {"census", {{"requests", st.census_requests}, {"same_context", st.census_same_context}, {"decode_rows", st.census_decode_rows}, {"rows_sharing", st.census_rows_sharing},
                            {"shared_positions", st.census_shared_positions}, {"sharing_positions", st.census_sharing_positions}, {"decode_positions", st.census_decode_positions}}},
                {"workers", per}};
    const json mj = json::parse(mem, nullptr, false);
    if (!mj.is_discarded() && mj.contains("kv_pools")) {
        for (const char * pool : {"global", "local"}) {
            if (!mj["kv_pools"].contains(pool)) continue;
            const json & p = mj["kv_pools"][pool];
            const double in_use = p.value("gpu_bytes_in_use", 0.0), saved = p.value("bytes_saved_by_sharing", 0.0);
            out["kv"][pool] = {{"gpu_bytes_in_use", in_use}, {"bytes_saved_by_sharing", saved}, {"pages_shared", p.value("pages_shared", 0)}, {"references", p.value("references", 0)},
                               {"copies_on_write", p.value("copies_on_write", 0)}, {"share_ratio", in_use + saved > 0 ? saved / (in_use + saved) : 0.0}};
        }
    }
    std::printf("COOP arm %s common %d children %d private %d | logical prompt tokens %ld, dedup ratio %.3f | prompt rows evaluated %llu (submitted %ld, by snapshot %llu) repeated %llu | preload %.2f s, all started %.2f s, ttft p50 %.2f p95 %.2f max %.2f | "
                "wall %.1f s, generated %ld = %.1f tok/s wall | completed %d success %d of %d, %.2f s wall per completed | kv positions %lld",
                arm.c_str(), L, N, P, logical_prompt, logical_prompt > 0 ? 1.0 - (double) rows / (double) logical_prompt : 0.0, (unsigned long long) rows, prompt_submitted, (unsigned long long) (st.cached_tokens - st0.cached_tokens), (unsigned long long) repeated,
                preload_s, pct(ttft, 1.0), pct(ttft, 0.5), pct(ttft, 0.95), pct(ttft, 1.0), wall, generated, (double) generated / wall, completed, success, N,
                completed ? wall / completed : 0.0, (long long) used);
    std::printf(" | assignment complete after (from the start of the cell) mean %.1f p50 %.1f p95 %.1f s; from the worker's own first pass mean %.1f p50 %.1f p95 %.1f s | replies hash %016llx%s",
                mean(done_at), pct(done_at, 0.5), pct(done_at, 0.95), mean(done_own), pct(done_own, 0.5), pct(done_own, 0.95), (unsigned long long) replies_hash, g_greedy ? " (greedy)" : "");
    out["timing"] = {{"steps", st.steps}, {"decode_steps", st.decode_steps}, {"decode_step_s", st.decode_step_s}, {"busy_s", st.busy_s},
                     {"pure_decode_steps", st.pure_decode_steps}, {"pure_decode_step_s", st.pure_decode_step_s}, {"mixed_steps", st.mixed_steps}, {"mixed_step_s", st.mixed_step_s},
                     {"prefill_only_steps", st.prefill_only_steps}, {"prefill_only_step_s", st.prefill_only_step_s},
                     {"step_plan_s", st.step_plan_s}, {"post_step_s", st.post_step_s}, {"cmd_s", st.cmd_s}, {"token_choice_s", st.token_choice_s},
                     {"token_deliver_s", st.token_deliver_s}, {"host_sample_s", st.host_sample_s}, {"choice_logits_s", st.choice_logits_s},
                     {"choice_logits_calls", st.choice_logits_calls}, {"choice_candidates_s", st.choice_candidates_s}, {"snapshot_copy_s", st.snapshot_copy_s},
                     {"idle_s", st.idle_s}, {"idle_no_job_s", st.idle_no_job_s}, {"idle_blocked_s", st.idle_blocked_s}, {"rotate_s", st.rotate_s}, {"defrag_s", st.defrag_s},
                     {"relocation_s", st.relocation_s}, {"prefix_wait_s", st.prefix_wait_s}};
    std::printf(" | TIMING %s", out["timing"].dump().c_str());
    if (out.contains("kv"))
        for (const char * pool : {"global", "local"})
            if (out["kv"].contains(pool))
                std::printf(" | %s %.2f GB in use, %.2f GB saved, share %.2f", pool, out["kv"][pool]["gpu_bytes_in_use"].get<double>() / 1e9, out["kv"][pool]["bytes_saved_by_sharing"].get<double>() / 1e9,
                            out["kv"][pool]["share_ratio"].get<double>());
    std::printf("\n");
    if (errors) std::printf("COOP arm %s common %d children %d private %d: %d workers ended with an ERROR (cell not valid)\n", arm.c_str(), L, N, P, errors);
    if (!out_path.empty()) std::ofstream(out_path) << out.dump(1) << "\n";
    for (int k = 0; k < N; ++k) sched.release(ctx[(size_t) k]);
    if (parent >= 0) sched.release(parent);
    for (CtxId c : extra) sched.release(c);
    sched.stats();                                               // (a call: the releases above have been carried out)
    sched.drop_snapshots();
    // a sequence that was the source of a copy is removed after the next pass: two small jobs make those passes, so
    // that the next cell starts with every sequence and every page free
    for (int i = 0; i < 2; ++i) {
        const CtxId c = sched.create();
        GenParams g;
        g.max_tokens = 1;
        sched.generate(c, std::vector<Token>(sys_toks.begin(), sys_toks.begin() + 2), g).get();
        sched.release(c);
    }
    sched.stats();
    if (eng.kv_free_positions() != free0)
        std::printf("COOP arm %s common %d children %d private %d: note: %lld K/V positions are still held after the cell\n", arm.c_str(), L, N, P, (long long) (free0 - eng.kv_free_positions()));
    return errors ? 1 : 0;
}
