// Muse Glimmer on the GPU, precision diagnosis: one teacher-forced pass with dumps. GPU: run it through a slot script.
// Diagnostic tool; it changes nothing in the engine. With HOUSHO_MUSE_KV_F32=1 in the environment the engine object
// keeps float32 K/V rows (diagnosis only, see cuda/muse_model.h).
//
//   muse_diag_dump model.gguf ids.txt out_dir [--chunk 1024] [--dump] [--count] [--special p,p,...] [--tbt FROM]
//   out_dir/top_ids.i32, top_vals.f32   [T][20] top-20 of every position
//   out_dir/hash.u64                    [T] hash of the bits of all logits of a position
//   out_dir/special_logits.f32          [n_special][n_vocab] all logits at the --special positions (in that order)
//   --count   f16.txt: per layer, what a float16 cast does to the float32 K and V rows (overflow, subnormal, zero)
//   --dump    (implies --count) L<k>.{k,v,att,xa,xf}.f32 of every position (cuda/muse_layer.h, MuseDiag); 10 GB for
//             2,675 tokens
//   --tbt FROM   afterwards, in another slot: positions [0, FROM) in chunks, then one token per step to the end;
//             the logits of those steps against the chunked pass, bit by bit (prefill against decode)
#include "housho/native/cuda/muse_model.h"

#include "muse_test_util.h"

#include <chrono>

using namespace housho::native;
using namespace housho::native::cuda;
using namespace muse_test;

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

template <class T> static void write_bin(const std::string & path, const std::vector<T> & v) {
    FILE * f = fopen(path.c_str(), "wb");
    if (!f || fwrite(v.data(), sizeof(T), v.size(), f) != v.size()) throw std::runtime_error("cannot write " + path);
    fclose(f);
}

int main(int argc, char ** argv) {
    if (argc < 4) return 2;
    setvbuf(stdout, nullptr, _IOLBF, 0);
    const std::string out = argv[3];
    int chunk = 1024, tbt = -1, gen = 0;
    bool dump = false, count = false;
    std::vector<int> special;
    // precision study: --layers LIST (dump these layers only), --inject DIR --inject-layers LIST (reverse injection),
    // --lin POSITIONS --lin-layers LIST (linear probe); LIST = comma separated layers or ranges a-b, or "all"
    std::string layers_s, inject_dir, inject_s, lin_rows_s, lin_layers_s;
    auto list = [](const std::string & v, int n) {
        std::vector<char> m((size_t) n, 0);
        std::stringstream ss(v);
        std::string x;
        while (std::getline(ss, x, ',')) {
            if (x == "all") { m.assign((size_t) n, 1); continue; }
            const size_t dash = x.find('-');
            const int a = atoi(x.c_str()), b = dash == std::string::npos ? a : atoi(x.c_str() + dash + 1);
            for (int i = a; i <= b && i < n; ++i)
                if (i >= 0) m[(size_t) i] = 1;
        }
        return m;
    };
    for (int a = 4; a < argc; ++a) {
        const std::string s = argv[a];
        if (a + 1 < argc && (s == "--layers" || s == "--inject" || s == "--inject-layers" || s == "--lin" || s == "--lin-layers")) {
            (s == "--layers" ? layers_s : s == "--inject" ? inject_dir : s == "--inject-layers" ? inject_s : s == "--lin" ? lin_rows_s : lin_layers_s) = argv[++a];
            continue;
        }
        if (s == "--chunk" && a + 1 < argc) chunk = atoi(argv[++a]);
        else if (s == "--gen" && a + 1 < argc) gen = atoi(argv[++a]);      // greedy continuation of N tokens: out_dir/gen_ids.txt (prompt + continuation)
        else if (s == "--tbt" && a + 1 < argc) tbt = atoi(argv[++a]);
        else if (s == "--dump") dump = count = true;
        else if (s == "--count") count = true;
        else if (s == "--special" && a + 1 < argc) {
            std::stringstream ss(argv[++a]);
            std::string x;
            while (std::getline(ss, x, ',')) special.push_back(atoi(x.c_str()));
        } else return 2;
    }
    try {
        Gguf g(argv[1]);
        const std::vector<int32_t> ids = read_ids(argv[2]);
        const int T = (int) ids.size();
        EngineOptions o;
        o.max_tokens = chunk, o.max_outputs = chunk, o.n_slots = 2;
        o.max_positions = ((T + gen + 63) / 64 + 1) * 64;
        o.kv_pages = (tbt >= 0 ? 4 : 2) * ((T + gen + 63) / 64) + (tbt >= 0 ? 40 : 4);     // --tbt: a second sequence, with room for both pools
        if (getenv("HOUSHO_MUSE_KV_LO")) o.kv_pages *= 2;      // pages with low-term planes are up to twice as large (the budget is in bytes)
        o.kv_poison = true;
        MuseGpu m(g, o);
        const MuseConfig & c = m.config();
        const int V = c.n_vocab;
        printf("muse_diag_dump: %d tokens, %d per step, K/V rows %s, page %zu B, loaded in %.1f s\n%s", T, chunk, m.kv_f32() ? "float32 (DIAGNOSIS)" : "float16", m.kv_page_bytes(),
               m.load_seconds, m.vram().table().c_str());
        MuseDiag dg;
        dg.dump = dump, dg.dir = out;
        if (!layers_s.empty()) dg.layers = list(layers_s, c.n_layer);
        if (!inject_dir.empty()) dg.inject_dir = inject_dir, dg.inject = list(inject_s, c.n_layer), count = true;
        if (!lin_rows_s.empty()) {
            std::stringstream ss(lin_rows_s);
            std::string x;
            while (std::getline(ss, x, ',')) dg.lin_rows.push_back(atoi(x.c_str()));
            std::sort(dg.lin_rows.begin(), dg.lin_rows.end());
            dg.lin_layers = list(lin_layers_s, c.n_layer), count = true;
        }
        for (int l = 0; l < c.n_layer; ++l)
            for (const char * n : {"k", "v", "att", "xa", "xf", "in_h1", "in_att", "in_h2", "in_ff", "q.tc", "q.sc", "k.tc", "k.sc", "v.tc", "v.sc", "gate.tc", "gate.sc", "o.tc", "o.sc",
                                   "ffn_gate.tc", "ffn_gate.sc", "ffn_up.tc", "ffn_up.sc", "ffn_down.tc", "ffn_down.sc"})
                if (dump || !dg.lin_rows.empty()) remove((out + "/L" + std::to_string(l) + "." + n + ".f32").c_str());
        if (count) m.set_diag(&dg);
        std::vector<int32_t> top_ids((size_t) T * 20), am;
        std::vector<float> top_vals((size_t) T * 20), lg, sp(special.size() * (size_t) V);
        std::vector<uint64_t> hash((size_t) T);
        const double t0 = now();
        for (int at = 0; at < T; at += chunk) {
            const int n = std::min(chunk, T - at);
            dg.row0 = at;
            m.decode(std::vector<int32_t>(ids.begin() + at, ids.begin() + at + n), std::vector<int>((size_t) n, 0), {}, &am, &lg);
#pragma omp parallel for num_threads(8)
            for (int i = 0; i < n; ++i) {
                const TopRow r = top_k(&lg[(size_t) i * V], V, 20);
                for (int j = 0; j < 20; ++j) top_ids[(size_t) (at + i) * 20 + j] = r[(size_t) j].first, top_vals[(size_t) (at + i) * 20 + j] = r[(size_t) j].second;
                hash[(size_t) (at + i)] = hash_bits(&lg[(size_t) i * V], (size_t) V);
            }
            for (size_t k = 0; k < special.size(); ++k)
                if (special[k] >= at && special[k] < at + n) memcpy(&sp[k * V], &lg[(size_t) (special[k] - at) * V], (size_t) V * 4);
            printf("  %d / %d positions, %.1f s\n", at + n, T, now() - t0);
        }
        m.set_diag(nullptr);
        if (gen > 0) {
            std::vector<int32_t> all = ids;
            int32_t next = am.back();
            for (int i = 0; i < gen; ++i) {
                all.push_back(next);
                if (i + 1 < gen) m.decode({next}, {0}, {}, &am), next = am.back();
            }
            FILE * f = fopen((out + "/gen_ids.txt").c_str(), "w");
            if (!f) throw std::runtime_error("cannot write gen_ids.txt");
            for (int32_t v : all) fprintf(f, "%d ", v);
            fprintf(f, "\n");
            fclose(f);
            printf("greedy continuation: %d tokens after the %d of the prompt\n", gen, T);
        }
        write_bin(out + "/top_ids.i32", top_ids), write_bin(out + "/top_vals.f32", top_vals), write_bin(out + "/hash.u64", hash), write_bin(out + "/special_logits.f32", sp);
        if (count) {
            FILE * f = fopen((out + "/f16.txt").c_str(), "w");
            if (!f) throw std::runtime_error("cannot write f16.txt");
            fprintf(f, "layer kind K>65504 K_subnormal K_zero K_notfinite maxK V>65504 V_subnormal V_zero V_notfinite maxV n_elements\n");
            MuseDiagCount tk, tv;
            for (size_t l = 0; l < dg.k.size(); ++l) {
                const MuseDiagCount & k = dg.k[l], & v = dg.v[l];
                fprintf(f, "%zu %s %ld %ld %ld %ld %.6g %ld %ld %ld %ld %.6g %ld\n", l, c.sliding[l] ? "local" : "global", k.overflow, k.subnormal, k.to_zero, k.not_finite, (double) k.max_abs,
                        v.overflow, v.subnormal, v.to_zero, v.not_finite, (double) v.max_abs, k.elements);
                tk.overflow += k.overflow, tk.subnormal += k.subnormal, tk.to_zero += k.to_zero, tk.not_finite += k.not_finite, tk.elements += k.elements, tk.max_abs = std::max(tk.max_abs, k.max_abs);
                tv.overflow += v.overflow, tv.subnormal += v.subnormal, tv.to_zero += v.to_zero, tv.not_finite += v.not_finite, tv.elements += v.elements, tv.max_abs = std::max(tv.max_abs, v.max_abs);
            }
            fclose(f);
            printf("float16 cast of the float32 K rows, all layers: %ld elements, %ld beyond 65,504, %ld subnormal, %ld to zero, %ld not finite, largest |K| %.6g\n", tk.elements, tk.overflow,
                   tk.subnormal, tk.to_zero, tk.not_finite, (double) tk.max_abs);
            printf("float16 cast of the float32 V rows, all layers: %ld elements, %ld beyond 65,504, %ld subnormal, %ld to zero, %ld not finite, largest |V| %.6g\n", tv.elements, tv.overflow,
                   tv.subnormal, tv.to_zero, tv.not_finite, (double) tv.max_abs);
        }
        int fail = 0;
        if (tbt >= 0 && tbt < T) {
            for (int at = 0; at < tbt; at += chunk) {
                const int n = std::min(chunk, tbt - at);
                m.decode(std::vector<int32_t>(ids.begin() + at, ids.begin() + at + n), std::vector<int>((size_t) n, 1), std::vector<char>((size_t) n, 0), nullptr);
            }
            int same = 0, first = -1;
            const double t1 = now();
            lg.resize((size_t) V);
            for (int p = tbt; p < T; ++p) {
                m.decode({ids[(size_t) p]}, {1}, {}, &am);
                m.read_logits(0, lg.data());
                if (hash_bits(lg.data(), (size_t) V) == hash[(size_t) p]) ++same;
                else if (first < 0) first = p;
            }
            printf("PREFILL vs DECODE: positions %d .. %d one token per step (%.1f ms per step) against the %d-row chunks: %d / %d bit-identical (all %d logits)%s\n", tbt, T - 1,
                   (now() - t1) * 1000 / (T - tbt), chunk, same, T - tbt, V, same == T - tbt ? "" : " -- DIFFERENT");
            if (first >= 0) printf("  first difference at position %d\n", first);
            fail += same != T - tbt;
        }
        printf("MUSE_DIAG_DUMP DONE\n");
        return fail;
    } catch (const std::exception & e) {
        fprintf(stderr, "muse_diag_dump: %s\n", e.what());
        return 1;
    }
}
