// Muse Glimmer: the in-tree CPU reference (MuseRef) against the study's independent float32 reference ("reference B",
// tools/torch_ref.py of the study; numerical check only, nothing of it is linked). CPU only.
//
//   muse_ref_check model.gguf ids.txt [--ref ref.json] [--hidden dir] [--out out.json] [--kvf16] [--threads N]
//                  [--chunk C] [--gen N]
//   ids.txt     token ids including the leading BOS
//   --ref       top-20 dump of the reference (and ref.json.last.f32: all logits of the last position)
//   --hidden    directory with hidden_L<k>.f32: the reference's residual after layer k, last position
//   --out       writes this run in the same format (out.json, out.json.last.f32, and out.json.gen.txt with --gen)
//   --kvf16     K and V rows rounded to float16 as the GPU engine stores them
//   diagnosis (one precision factor at a time; see MuseRefOptions):
//   --kf16 / --vf16      only K / only V rounded to float16;  --f16-layers 1|2  in the global / sliding layers only
//   --actf16             activations rounded to float16 before every weight matrix
//   --dump DIR           per-layer rows of every position appended to DIR/L<k>.{k,v,att,xa,xf}.f32 (10 GB for 2,675
//                        tokens; DIR must exist and hold no such files)
//   --chunk C   tokens per forward call (default: all at once); C = 1 is token-by-token decoding with the K/V rows
//   --gen N     then N greedy tokens, one per call (argmax; the first maximum)
#include "housho/native/muse_ref.h"

#include "muse_test_util.h"

#include <chrono>

using namespace housho::native;
using namespace muse_test;

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main(int argc, char ** argv) {
    if (argc < 3) return 2;
    std::string ref_path, hidden_dir, out_path;
    MuseRefOptions opt;
    int chunk = 0, gen = 0;
    for (int a = 3; a < argc; ++a) {
        const std::string s = argv[a];
        if (s == "--ref" && a + 1 < argc) ref_path = argv[++a];
        else if (s == "--hidden" && a + 1 < argc) hidden_dir = argv[++a];
        else if (s == "--out" && a + 1 < argc) out_path = argv[++a];
        else if (s == "--kvf16") opt.kv_f16 = true;
        else if (s == "--kf16") opt.k_f16 = true;
        else if (s == "--vf16") opt.v_f16 = true;
        else if (s == "--f16-layers" && a + 1 < argc) opt.f16_layers = atoi(argv[++a]);
        else if (s == "--actf16") opt.act_f16 = true;
        else if (s == "--dump" && a + 1 < argc) opt.dump_dir = argv[++a];
        else if (s == "--threads" && a + 1 < argc) opt.threads = atoi(argv[++a]);
        else if (s == "--chunk" && a + 1 < argc) chunk = atoi(argv[++a]);
        else if (s == "--gen" && a + 1 < argc) gen = atoi(argv[++a]);
        else return 2;
    }
    try {
        Gguf g(argv[1]);
        MuseRef ref(g, opt);
        const MuseConfig & c = ref.config();
        const std::vector<int32_t> ids = read_ids(argv[2]);
        const int T = (int) ids.size(), d = c.n_embd, V = c.n_vocab;
        if (chunk <= 0) chunk = T;
        printf("muse_ref_check: %d tokens, %d per call, K/V rows %s, %d threads\n", T, chunk, opt.kv_f16 ? "float16" : "float32", opt.threads);

        MuseSeq seq = ref.new_seq();
        TopDump mine;
        mine.tokens = ids;
        std::vector<float> y, lg, last;
        MuseTrace trace;
        const double t0 = now();
        for (int at = 0; at < T; at += chunk) {
            const int n = std::min(chunk, T - at);
            ref.forward(seq, ids.data() + at, n, y, at + n == T ? &trace : nullptr);
            for (int b = 0; b < n; b += 64) {       // logits in blocks of 64 rows: 52 MiB at a time
                const int m = std::min(64, n - b);
                lg.resize((size_t) m * V);
                ref.logits(&y[(size_t) b * d], m, lg.data());
                for (int i = 0; i < m; ++i) mine.rows.push_back(top_k(&lg[(size_t) i * V], V, 20));
                if (at + b + m == T) last.assign(lg.end() - V, lg.end());
            }
            if (chunk > 1 || at % 16 == 0) fprintf(stderr, "  %d / %d tokens, %.0f s\n", at + n, T, now() - t0);
        }
        printf("forward: %.1f s\n", now() - t0);

        int fail = 0;
        if (!ref_path.empty()) {
            const TopDump rd = read_dump(ref_path);
            if (rd.tokens != ids) printf("WARNING: the reference dump was made for other tokens\n"), ++fail;
            const TopStats s = compare(rd, mine);
            print_stats("MuseRef vs reference B", s);
            if (T > c.sliding_window) {
                print_stats("  positions inside the first window", compare(rd, mine, 0, c.sliding_window));
                print_stats("  positions beyond the window", compare(rd, mine, c.sliding_window, T));
            }
            const std::vector<float> rl = read_f32(ref_path + ".last.f32");
            if ((int) rl.size() == V) print_full("MuseRef vs reference B", last.data(), rl.data(), V);
            if (s.top1 != s.positions) printf("NOTE: argmax differs at %d positions\n", s.positions - s.top1);
        }
        if (!hidden_dir.empty()) {
            printf("residual after each layer, last position, against the reference: layer  max |d|  |d| / |ref| (RMS)\n");
            for (int l = 0; l < c.n_layer; ++l) {
                const std::vector<float> hr = read_f32(hidden_dir + "/hidden_L" + std::to_string(l) + ".f32");
                if ((int) hr.size() != d) throw std::runtime_error("hidden dump of unexpected size");
                double mx, rel;
                hidden_err(trace.hidden[(size_t) l].data(), hr.data(), d, &mx, &rel);
                printf("  L%-2d %s  %.3e  %.3e\n", l, c.sliding[(size_t) l] ? "window" : "full  ", mx, rel);
            }
        }
        std::vector<int32_t> out_gen;
        if (gen > 0) {
            int32_t tok = mine.rows.back()[0].first;
            const double t1 = now();
            lg.resize((size_t) V);
            for (int i = 0; i < gen; ++i) {
                out_gen.push_back(tok);
                ref.forward(seq, &tok, 1, y);
                ref.logits(y.data(), 1, lg.data());
                tok = top_k(lg.data(), V, 1)[0].first;
                fprintf(stderr, "  generated %d / %d (%.0f s)\n", i + 1, gen, now() - t1);
            }
            printf("greedy continuation (%d tokens, %.1f s per token):", gen, (now() - t1) / gen);
            for (int32_t t : out_gen) printf(" %d", t);
            printf("\n");
        }
        if (!out_path.empty()) {
            write_dump(out_path, opt.kv_f16 ? "housho MuseRef kvf16" : "housho MuseRef", mine);
            FILE * f = fopen((out_path + ".last.f32").c_str(), "wb");
            fwrite(last.data(), 4, last.size(), f);
            fclose(f);
            if (gen > 0) {
                f = fopen((out_path + ".gen.txt").c_str(), "w");
                for (int32_t t : out_gen) fprintf(f, "%d\n", t);
                fclose(f);
            }
        }
        return fail ? 1 : 0;
    } catch (const std::exception & e) {
        fprintf(stderr, "muse_ref_check: %s\n", e.what());
        return 1;
    }
}
