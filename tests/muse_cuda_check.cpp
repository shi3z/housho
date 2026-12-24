// Muse Glimmer on the GPU (MuseGpu) against the references, and its invariances. GPU: run it through a slot script.
//
//   muse_cuda_check model.gguf --ref DIR --cpu DIR --out DIR --sections LIST [--layers N] [--gen N]
//   --ref   the study's reference directory: <name>.hf_ids.txt, <name>.torch.json (+ .last.f32), <name>.hidden/
//   --cpu   dumps of the in-tree CPU reference (tests/muse_ref_check --out): <name>.cpu.json, <name>.cpu_kvf16.json,
//           chat957.cpu*.json.gen.txt
//   --out   where this run writes <name>.gpu.json (+ .last.f32)
//   sections (comma separated, run in this order):
//     tf      teacher forcing of short (34 tokens), chat957, long2675 in 1,024-row chunks: logits of every position
//             against reference B and the CPU reference; residual after every layer; VRAM
//     chunk   the same prompts in 64-row chunks, 333-row chunks, token by token: bit identity with the 1,024-row run
//     batch   several sequences in one step against each alone: bit identity
//     gen     greedy generation from the chat957 prompt, text, comparison with the CPU reference's continuation
//     fork    fork after the prompt, both sides continue (copy on write); eviction to the host tier and back
//     speed   first numbers of this unoptimised path: prompt tokens/s in 1,024-row chunks, ms per decode step
//     long    with --layers N (a truncated model: values are meaningless, shapes are not): a context of 100,352
//             positions in 1,024-row chunks, then 1-row steps on top of it, in the fixed workspace
//     p16k    the whole model: 1,024-row chunks up to 17,408 positions, then 1-row steps
#include "housho/native/cuda/muse_model.h"
#include "housho/native/tokenizer.h"

#include "muse_test_util.h"

#include <chrono>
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

struct Run {
    TopDump dump;                   // top-20 of every position
    std::vector<uint64_t> hash;     // hash of the bits of all logits of every position
    std::vector<float> last;        // all logits of the last position
    double seconds = 0;
};

static void collect(Run & r, const std::vector<float> & lg, int n, int V, bool is_end) {
    const size_t base = r.dump.rows.size();
    r.dump.rows.resize(base + (size_t) n);
    r.hash.resize(base + (size_t) n);
#pragma omp parallel for num_threads(8)
    for (int i = 0; i < n; ++i) {
        r.dump.rows[base + (size_t) i] = top_k(&lg[(size_t) i * V], V, 20);
        r.hash[base + (size_t) i] = hash_bits(&lg[(size_t) i * V], (size_t) V);
    }
    if (is_end) r.last.assign(lg.end() - V, lg.end());
}

// Feeds ids[from, to) to the slot, `chunk` tokens per step, and collects the logits of every position.
static void feed(MuseGpu & m, int slot, const std::vector<int32_t> & ids, int from, int to, int chunk, Run & r) {
    const int V = m.n_vocab();
    std::vector<float> lg;
    std::vector<int32_t> am;
    const double t0 = now();
    for (int at = from; at < to; at += chunk) {
        const int n = std::min(chunk, to - at);
        const std::vector<int32_t> toks(ids.begin() + at, ids.begin() + at + n);
        m.decode(toks, std::vector<int>((size_t) n, slot), {}, &am, &lg);
        collect(r, lg, n, V, at + n == to);
    }
    r.seconds += now() - t0;
}

// How many positions of two runs have bit-identical logits, and how far the others are apart.
static bool same_bits(const char * label, const Run & a, const Run & b, int a_from = 0) {
    const int n = (int) b.hash.size();
    int same = 0, first = -1;
    for (int i = 0; i < n; ++i) {
        if (a.hash[(size_t) (a_from + i)] == b.hash[(size_t) i]) ++same;
        else if (first < 0) first = i;
    }
    TopDump as;
    as.rows.assign(a.dump.rows.begin() + a_from, a.dump.rows.begin() + a_from + n);
    const TopStats s = compare(as, b.dump);
    printf("%-66s %5d / %5d positions bit-identical (all %d logits)", label, same, n, 202048);
    if (same != n) printf("; first difference at %d; top-1 equal %d / %d, |dlogit| over the top-20 max %.3g mean %.3g", first, s.top1, s.positions, s.max_d, s.n_d ? s.sum_d / s.n_d : 0.0);
    printf("\n");
    fflush(stdout);
    return same == n;
}

static void against(const char * what, const std::string & path, const Run & r, int window) {
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) {
        printf("  (%s: %s not there)\n", what, path.c_str());
        return;
    }
    fclose(f);
    const TopDump rd = read_dump(path);
    if (rd.tokens != r.dump.tokens) printf("  WARNING: %s was made for other tokens\n", path.c_str());
    print_stats((std::string("  GPU vs ") + what).c_str(), compare(rd, r.dump));
    if ((int) r.dump.rows.size() > window) {
        print_stats("    positions 0 .. window-1", compare(rd, r.dump, 0, window));
        print_stats("    positions beyond the window", compare(rd, r.dump, window, (int) r.dump.rows.size()));
    }
    const std::vector<float> rl = read_f32(path + ".last.f32");
    if (rl.size() == r.last.size()) print_full((std::string("  GPU vs ") + what).c_str(), r.last.data(), rl.data(), (int) rl.size());
    fflush(stdout);
}

int main(int argc, char ** argv) {
    if (argc < 2) return 2;
    setvbuf(stdout, nullptr, _IOLBF, 0);
    std::string ref_dir, cpu_dir, out_dir, sections;
    int n_layers = -1, gen_n = 200;
    for (int a = 2; a < argc; ++a) {
        const std::string s = argv[a];
        if (s == "--ref" && a + 1 < argc) ref_dir = argv[++a];
        else if (s == "--cpu" && a + 1 < argc) cpu_dir = argv[++a];
        else if (s == "--out" && a + 1 < argc) out_dir = argv[++a];
        else if (s == "--sections" && a + 1 < argc) sections = argv[++a];
        else if (s == "--layers" && a + 1 < argc) n_layers = atoi(argv[++a]);
        else if (s == "--gen" && a + 1 < argc) gen_n = atoi(argv[++a]);
        else return 2;
    }
    std::set<std::string> sec;
    {
        std::stringstream ss(sections);
        std::string s;
        while (std::getline(ss, s, ',')) sec.insert(s);
    }
    int fail = 0;
    try {
        Gguf g(argv[1]);
        const bool want_long = sec.count("long") > 0, want_p16k = sec.count("p16k") > 0;
        EngineOptions o;
        o.max_tokens = 1024, o.max_outputs = 1024, o.n_slots = 40;
        o.max_positions = want_long ? 102400 : 20480;
        o.kv_pages = want_long ? 1700 : 700;        // 3.25 MiB each
        o.kv_host_pages = sec.count("fork") ? 128 : 0;
        o.kv_poison = true;                         // a row nobody wrote is NaN: reading one would show in the logits
        o.n_layers = n_layers;
        printf("GPU before load: %s (temperature, clock, memory used)\n", smi().c_str());
        MuseGpu m(g, o);
        const MuseConfig & c = m.config();
        const int V = c.n_vocab, d = c.n_embd, W = c.sliding_window;
        printf("loaded in %.1f s; layers %d of %d; page pool %d pages of %zu B (%.0f B per position), indexer width %d; host tier %s\n", m.load_seconds, n_layers < 0 ? c.n_layer : n_layers,
               c.n_layer, o.kv_pages, m.kv_page_bytes(), m.kv_page_bytes() / 64.0, m.kv_idx_width(), m.kv_tiered() ? "on" : "off");
        printf("GPU after load: %s\n%s", smi().c_str(), m.vram().table().c_str());
        const char * names[3] = {"short", "chat957", "long2675"};
        std::vector<int32_t> ids[3];
        for (int p = 0; p < 3; ++p) ids[p] = read_ids(ref_dir + "/" + names[p] + ".hf_ids.txt");
        Run base[3];
        bool have_base = false;

        if (sec.count("tf") || sec.count("chunk") || sec.count("batch")) {
            printf("\n==== tf: teacher forcing, 1,024-row chunks\n");
            for (int p = 0; p < 3; ++p) {
                const int T = (int) ids[p].size();
                std::vector<std::vector<float>> trace;
                const bool tr = T <= 1024 && sec.count("tf");
                if (tr) m.set_trace(&trace);
                const int free0 = m.kv_pages_free();
                base[p].dump.tokens = ids[p];
                feed(m, 0, ids[p], 0, T, 1024, base[p]);
                m.set_trace(nullptr);
                const int used = free0 - m.kv_pages_free();
                printf("%s: %d tokens in %.2f s (logits of every position read back); pages used %d = %.0f B per position held, %.3f MiB per 1,000 positions\n", names[p], T,
                       base[p].seconds, used, (double) used * m.kv_page_bytes() / T, (double) used * m.kv_page_bytes() / T * 1000 / 1048576.0);
                m.release(0);
                if (!sec.count("tf")) continue;
                against("reference B (float32, independent)", ref_dir + "/" + names[p] + ".torch.json", base[p], W);
                against("CPU reference MuseRef (float32 K/V)", cpu_dir + "/" + names[p] + ".cpu.json", base[p], W);
                against("CPU reference MuseRef (float16 K/V)", cpu_dir + "/" + names[p] + ".cpu_kvf16.json", base[p], W);
                if (!out_dir.empty()) {
                    write_dump(out_dir + "/" + names[p] + ".gpu.json", "housho MuseGpu", base[p].dump);
                    FILE * f = fopen((out_dir + "/" + names[p] + ".gpu.json.last.f32").c_str(), "wb");
                    if (f) fwrite(base[p].last.data(), 4, base[p].last.size(), f), fclose(f);
                }
                if (tr) {
                    printf("  residual after each layer, last position, GPU against reference B: layer  max |d|  |d| / |ref| (RMS)\n");
                    for (int l = 0; l < (int) trace.size(); ++l) {
                        FILE * f = fopen((ref_dir + "/" + names[p] + ".hidden/hidden_L" + std::to_string(l) + ".f32").c_str(), "rb");
                        if (!f) break;
                        fclose(f);
                        const std::vector<float> hr = read_f32(ref_dir + "/" + names[p] + ".hidden/hidden_L" + std::to_string(l) + ".f32");
                        double mx, rel;
                        hidden_err(trace[(size_t) l].data(), hr.data(), d, &mx, &rel);
                        printf("    L%-2d %s  %.3e  %.3e\n", l, c.sliding[(size_t) l] ? "window" : "full  ", mx, rel);
                    }
                }
            }
            have_base = true;
            printf("%s", m.vram().table().c_str());
            printf("GPU: %s\n", smi().c_str());
        }

        if (sec.count("chunk") && have_base) {
            printf("\n==== chunk: other chunkings against the 1,024-row run\n");
            bool all = true;
            for (int p = 0; p < 3; ++p) {
                const int T = (int) ids[p].size();
                for (int chunk : {64, 333}) {
                    if (chunk >= T) continue;
                    Run r;
                    feed(m, 0, ids[p], 0, T, chunk, r);
                    m.release(0);
                    all &= same_bits((std::string(names[p]) + ", " + std::to_string(chunk) + "-row chunks (" + std::to_string(r.seconds).substr(0, 5) + " s)").c_str(), base[p], r);
                }
                // token by token: everything for the two shorter prompts; for the long one the last 300 positions (all
                // beyond the window) on top of 1,024-row chunks
                const int from = T > 1024 ? T - 300 : 0;
                Run pre, r;
                if (from > 0) feed(m, 0, ids[p], 0, from, 1024, pre);
                feed(m, 0, ids[p], from, T, 1, r);
                m.release(0);
                all &= same_bits((std::string(names[p]) + ", token by token from position " + std::to_string(from) + " (" + std::to_string(r.seconds * 1000 / (T - from)).substr(0, 5) + " ms per step)").c_str(),
                                 base[p], r, from);
            }
            printf("CHUNK INVARIANCE: %s\n", all ? "bit-identical in every case" : "NOT bit-identical");
            fail += !all;
        }

        if (sec.count("batch") && have_base) {
            printf("\n==== batch: several sequences in one step against each alone\n");
            bool all = true;
            {
                // three prompt runs per step: 5 tokens of short, 100 of chat957, 300 of long2675 (slots 1, 2, 3)
                const int per[3] = {5, 100, 300};
                int at[3] = {0, 0, 0};
                Run r[3];
                std::vector<float> lg;
                std::vector<int32_t> am;
                for (;;) {
                    std::vector<int32_t> toks;
                    std::vector<int> slots;
                    int n[3];
                    for (int p = 0; p < 3; ++p) {
                        n[p] = std::min(per[p], (int) ids[p].size() - at[p]);
                        for (int i = 0; i < n[p]; ++i) toks.push_back(ids[p][(size_t) (at[p] + i)]), slots.push_back(1 + p);
                    }
                    if (toks.empty()) break;
                    m.decode(toks, slots, {}, &am, &lg);
                    size_t off = 0;
                    for (int p = 0; p < 3; ++p) {
                        if (!n[p]) continue;
                        const std::vector<float> part(lg.begin() + (long) (off * V), lg.begin() + (long) ((off + (size_t) n[p]) * V));
                        collect(r[p], part, n[p], V, false);
                        off += (size_t) n[p], at[p] += n[p];
                    }
                }
                for (int p = 0; p < 3; ++p) {
                    all &= same_bits((std::string(names[p]) + " as a run of <= " + std::to_string(per[p]) + " beside two other sequences").c_str(), base[p], r[p]);
                    m.release(1 + p);
                }
            }
            {
                // eight sequences, one token each per step: chat957 in slots 4..7 and short in slots 8..11, 200 steps
                Run r[8];
                std::vector<float> lg;
                std::vector<int32_t> am;
                for (int k = 0; k < 200; ++k) {
                    std::vector<int32_t> toks;
                    std::vector<int> slots;
                    for (int s = 0; s < 8; ++s) {
                        const std::vector<int32_t> & src = ids[s < 4 ? 1 : 0];
                        if (k < (int) src.size()) toks.push_back(src[(size_t) k]), slots.push_back(4 + s);
                    }
                    m.decode(toks, slots, {}, &am, &lg);
                    for (size_t i = 0; i < toks.size(); ++i) {
                        const std::vector<float> part(lg.begin() + (long) (i * V), lg.begin() + (long) ((i + 1) * V));
                        collect(r[slots[i] - 4], part, 1, V, false);
                    }
                }
                for (int s = 0; s < 8; ++s) {
                    all &= same_bits((std::string(names[s < 4 ? 1 : 0]) + " token by token, one of 8 (then 4) sequences per step, slot " + std::to_string(4 + s)).c_str(), base[s < 4 ? 1 : 0], r[s]);
                    m.release(4 + s);
                }
            }
            m.kv_check();
            printf("BATCH INVARIANCE: %s\n", all ? "bit-identical in every case" : "NOT bit-identical");
            fail += !all;
        }

        std::vector<int32_t> gen_tokens;
        std::vector<uint64_t> gen_hash;
        const int G = 38, F = 39;       // slots: generation, its fork
        if (sec.count("gen") || sec.count("fork") || sec.count("speed")) {
            printf("\n==== gen: greedy generation from the chat957 prompt (rendered chat template, ends with the generation prompt)\n");
            Tokenizer tok(g);
            const std::vector<int32_t> & pr = ids[1];
            const int T = (int) pr.size();
            std::vector<char> want((size_t) T, 0);
            want.back() = 1;
            std::vector<int32_t> am;
            std::vector<float> lg((size_t) V);
            m.decode(pr, std::vector<int>((size_t) T, G), want, &am);
            if (sec.count("fork")) m.fork(G, F);    // F shares every page of G, the partial last page included
            std::vector<float> gap;
            const double t0 = now();
            int32_t t = am[0];
            for (int i = 0; i < gen_n; ++i) {
                gen_tokens.push_back(t);
                m.decode({t}, {G}, {}, &am);
                m.read_logits(0, lg.data());
                gen_hash.push_back(hash_bits(lg.data(), (size_t) V));
                const TopRow top = top_k(lg.data(), V, 2);
                gap.push_back(top[0].second - top[1].second);
                if (t == c.eos || t == c.eot) break;
                t = am[0];
            }
            const double dt = now() - t0;
            printf("%zu tokens in %.2f s (%.1f ms per step, one sequence, logits read back every step)\n", gen_tokens.size(), dt, dt * 1000 / gen_tokens.size());
            printf("ids:");
            for (int32_t x : gen_tokens) printf(" %d", x);
            printf("\n---- text\n%s\n---- end of text\n", tok.decode(gen_tokens, true).c_str());
            for (const char * v : {"cpu_kvf16", "cpu"}) {
                const std::string path = cpu_dir + "/chat957." + v + ".json.gen.txt";
                FILE * f = fopen(path.c_str(), "r");
                if (!f) {
                    printf("(no CPU continuation %s)\n", path.c_str());
                    continue;
                }
                fclose(f);
                const std::vector<int32_t> cg = read_ids(path);
                size_t same = 0;
                while (same < cg.size() && same < gen_tokens.size() && cg[same] == gen_tokens[same]) ++same;
                printf("CPU reference (%s) greedy continuation: %zu tokens available; the first %zu are equal to the GPU's", v, cg.size(), same);
                if (same < cg.size() && same < gen_tokens.size())
                    printf("; at step %zu GPU %d, CPU %d, the GPU's top1 - top2 at the step before was %.4f", same, gen_tokens[same], cg[same], same ? (double) gap[same - 1] : 0.0);
                printf("\n");
                if (std::string(v) == "cpu_kvf16" && same < std::min<size_t>(32, cg.size())) printf("NOTE: differs within the first 32 tokens\n");
            }
        }

        if (sec.count("fork")) {
            printf("\n==== fork: the fork continues with the same tokens (copy on write of the shared last page), then eviction and return\n");
            std::vector<int32_t> am;
            std::vector<float> lg((size_t) V);
            const int n1 = std::min<int>(16, (int) gen_tokens.size()), n2 = std::min<int>(32, (int) gen_tokens.size());
            int same = 0;
            for (int i = 0; i < n1; ++i) {
                m.decode({gen_tokens[(size_t) i]}, {F}, {}, &am);
                m.read_logits(0, lg.data());
                same += hash_bits(lg.data(), (size_t) V) == gen_hash[(size_t) i];
            }
            printf("fork, %d steps: %d with logits bit-identical to the original's; copies on write so far %ld\n", n1, same, m.kv().copies_on_write());
            fail += same != n1;
            m.kv_check();
            if (m.kv_tiered()) {
                m.evict(F);
                m.evict(G);
                m.synchronize();
                const KvTierStats a = m.kv_tier();
                printf("evicted both: %ld pages copied to the host, %ld dropped, host pages in use %d\n", a.pages_to_host, a.pages_dropped, a.host_pages_in_use);
                same = 0;
                for (int i = n1; i < n2; ++i) {     // decode() brings the pages back
                    m.decode({gen_tokens[(size_t) i]}, {F}, {}, &am);
                    m.read_logits(0, lg.data());
                    same += hash_bits(lg.data(), (size_t) V) == gen_hash[(size_t) i];
                }
                const KvTierStats b = m.kv_tier();
                printf("after eviction, %d more steps on the fork: %d bit-identical; pages copied back %ld, restores %ld\n", n2 - n1, same, b.pages_to_gpu, b.restores);
                fail += same != n2 - n1;
                m.prefetch(G);
                m.kv_check();
            }
            m.release(F);
            m.kv_check();
            printf("FORK / COW / EVICTION: %s\n", fail ? "FAILED" : "ok");
        }

        if (sec.count("speed")) {
            printf("\n==== speed: FIRST NUMBERS OF AN UNOPTIMISED PATH (float32 products, no Tensor Cores, no fused projections)\n");
            printf("GPU before: %s (temperature C, SM clock, memory used)\n", smi().c_str());
            std::vector<int32_t> am;
            {
                const std::vector<int32_t> & pr = ids[2];
                for (int ch = 0; ch < 2; ++ch) {
                    std::vector<int32_t> toks(pr.begin() + ch * 1024, pr.begin() + (ch + 1) * 1024);
                    std::vector<char> want(1024, 0);
                    want.back() = 1;
                    const double t0 = now();
                    m.decode(toks, std::vector<int>(1024, 30), want, &am);
                    m.synchronize();
                    const double dt = now() - t0;
                    printf("prompt chunk of 1,024 rows at positions %d..%d (one output): %.2f s = %.1f tokens/s\n", ch * 1024, ch * 1024 + 1023, dt, 1024 / dt);
                }
                m.release(30);
            }
            // sequences forked from the prompt (957 positions each); 1, 8, 32 of them per step
            for (int s = 0; s < 32; ++s) m.fork(G, s);
            for (int n : {1, 8, 32}) {
                std::vector<int32_t> toks((size_t) n, 954);
                std::vector<int> slots;
                for (int s = 0; s < n; ++s) slots.push_back(s);
                for (int w = 0; w < 2; ++w) m.decode(toks, slots, {}, &am), toks = am;
                m.synchronize();
                const int steps = 12;
                const double t0 = now();
                for (int k = 0; k < steps; ++k) m.decode(toks, slots, {}, &am), toks = am;
                m.synchronize();
                const double dt = (now() - t0) / steps;
                printf("decode, %2d sequences per step (context about 1,000): %.1f ms per step = %.1f tokens/s in total\n", n, dt * 1000, n / dt);
            }
            for (int s = 0; s < 32; ++s) m.release(s);
            printf("GPU after: %s\n", smi().c_str());
        }

        if (want_long || want_p16k) {
            const int chunks = want_long ? 98 : 17;
            printf("\n==== %s: %d chunks of 1,024 rows, then 1-row steps on top (%s)\n", want_long ? "long" : "p16k", chunks,
                   n_layers < 0 ? "the whole model" : "TRUNCATED MODEL: only the first layers; values are not the model's");
            printf("GPU before: %s\n", smi().c_str());
            std::vector<int32_t> am;
            std::vector<float> lg;
            const std::vector<int32_t> & pr = ids[2];
            auto token_at = [&](long i) { return i == 0 ? pr[0] : pr[(size_t) (1 + (i - 1) % (long) (pr.size() - 1))]; };  // BOS once, then the long prompt repeated
            std::vector<char> want(1024, 0);
            want.back() = 1;
            const size_t ws0 = m.vram().bytes.at("compute workspace");
            for (int ch = 0; ch < chunks; ++ch) {
                std::vector<int32_t> toks;
                for (int i = 0; i < 1024; ++i) toks.push_back(token_at((long) ch * 1024 + i));
                const double t0 = now();
                m.decode(toks, std::vector<int>(1024, 0), want, &am, ch + 1 == chunks ? &lg : nullptr);
                m.synchronize();
                if (ch < 2 || ch + 1 == chunks || ch % 16 == 0) printf("  chunk at positions %d..%d: %.2f s\n", ch * 1024, ch * 1024 + 1023, now() - t0);
            }
            const uint64_t h_chunk = hash_bits(lg.data(), (size_t) V);
            // 1-row steps on a fork of the context; then, because the engine has no truncation, a second sequence is
            // built from the same tokens with its last position evaluated as a 1-row step
            const int P = chunks * 1024;
            {
                m.fork(0, 1);
                std::vector<float> l1;
                const double t0 = now();
                const int steps = 4;
                int32_t t = am[0];
                for (int k = 0; k < steps; ++k) m.decode({t}, {1}, {}, &am, &l1), t = am[0];
                printf("1-row steps at context %d: %.1f ms per step; logits finite: %s\n", P, (now() - t0) * 1000 / steps, std::isfinite(l1[0]) && std::isfinite(l1[(size_t) V - 1]) ? "yes" : "NO");
                m.release(1);
            }
            m.release(0);
            {
                // chunk boundary moved by one: 1,023-row chunks give the last position as the first row of a 1-row step
                std::vector<int32_t> toks;
                int at = 0;
                while (at < P - 1) {
                    const int n = std::min(1024, P - 1 - at);
                    toks.clear();
                    for (int i = 0; i < n; ++i) toks.push_back(token_at((long) at + i));
                    std::vector<char> w2((size_t) n, 0);
                    w2.back() = 1;
                    m.decode(toks, std::vector<int>((size_t) n, 2), w2, &am);
                    at += n;
                }
                std::vector<float> l1;
                const double t0 = now();
                m.decode({token_at((long) P - 1)}, {2}, {}, &am, &l1);
                const bool same = hash_bits(l1.data(), (size_t) V) == h_chunk;
                printf("position %d as a 1-row step over %d positions (%.1f ms) against the same position as the last row of a 1,024-row chunk: %s\n", P - 1, P - 1,
                       (now() - t0) * 1000, same ? "bit-identical" : "DIFFERENT");
                fail += !same;
                m.release(2);
            }
            const size_t ws1 = m.vram().bytes.at("compute workspace");
            printf("compute workspace before %zu B, after %zu B (fixed); pages in use %d of %d\n", ws0, ws1, m.kv().pages_in_use(), m.kv().pages_total());
            printf("%sGPU after: %s\n", m.vram().table().c_str(), smi().c_str());
        }
        m.kv_check();
    } catch (const std::exception & e) {
        printf("muse_cuda_check: EXCEPTION: %s\n", e.what());
        return 1;
    }
    printf("\nMUSE_CUDA_CHECK %s\n", fail ? "FAILED" : "DONE (no invariance failure)");
    return fail ? 1 : 0;
}
