// Perplexity of the Glimmer engine on token files (teacher forcing: the logits at position p score the token at p+1),
// and the agreement of its top-1 predictions with another run, to compare weight formats.
//   CUDA_VISIBLE_DEVICES=4 glimmer_ppl <checkpoint dir> [--int4] [--group 64|128] [--lm-bf16]
//       [--argmax-out f] [--argmax-ref f] <tokens.i32>...
#include "housho/native/cuda/glimmer_gpu.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>

using namespace housho::native;
using namespace housho::native::cuda;
using C = GlimmerConfig;

namespace {
template <class T> std::vector<T> read_file(const std::string & path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open " + path);
    const size_t bytes = (size_t) f.tellg();
    std::vector<T> v(bytes / sizeof(T));
    f.seekg(0);
    f.read((char *) v.data(), (std::streamsize) bytes);
    return v;
}
}  // namespace

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <checkpoint dir> [--int4] [--group N] [--lm-bf16] [--argmax-out f] [--argmax-ref f] <tokens.i32>...\n", argv[0]);
        return 2;
    }
    try {
        GlimmerGpu::Options opt;
        std::vector<std::string> files;
        std::string out_arg, ref_arg;
        for (int i = 2; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--int4") opt.int4 = true;
            else if (a == "--lm-bf16") opt.lm_head_int4 = false;
            else if (a == "--group" && i + 1 < argc) opt.group = atoi(argv[++i]);
            else if (a == "--argmax-out" && i + 1 < argc) out_arg = argv[++i];
            else if (a == "--argmax-ref" && i + 1 < argc) ref_arg = argv[++i];
            else files.push_back(a);
        }
        std::vector<std::vector<int32_t>> toks;
        int longest = 0;
        for (auto & f : files) {
            toks.push_back(read_file<int32_t>(f));
            longest = std::max(longest, (int) toks.back().size());
        }
        opt.n_seq = (int) files.size();
        opt.ctx_max = longest + 8;
        opt.max_tokens = 512;
        SafeTensors st(argv[1]);
        GlimmerGpu gpu(st, opt);
        printf("%s, %.2f GB on the GPU\n", opt.int4 ? ("INT4 group " + std::to_string(opt.group) + (opt.lm_head_int4 ? "" : ", lm_head bf16")).c_str() : "BF16", gpu.device_bytes() / 1e9);

        std::vector<int32_t> ref;
        if (!ref_arg.empty()) ref = read_file<int32_t>(ref_arg);
        std::vector<int32_t> mine;
        double nll_all = 0;
        long cnt_all = 0;
        for (size_t fi = 0; fi < files.size(); ++fi) {
            const auto & tk = toks[fi];
            const int n = (int) tk.size();
            double nll = 0;
            long cnt = 0;
            for (int from = 0; from < n; from += opt.max_tokens) {
                const int to = std::min(n, from + opt.max_tokens);
                std::vector<GlimmerItem> items;
                for (int i = from; i < to; ++i) items.push_back({tk[i], i, (int) fi, true});
                gpu.step(items);
                for (int i = from; i < to; ++i) {
                    const float * z = &gpu.logits()[(size_t) (i - from) * C::vocab];
                    mine.push_back(gpu.argmax()[i - from]);
                    if (i + 1 >= n) continue;
                    double mx = z[0];
                    for (int v = 1; v < C::vocab; ++v) mx = std::max(mx, (double) z[v]);
                    double sum = 0;
                    for (int v = 0; v < C::vocab; ++v) sum += std::exp((double) z[v] - mx);
                    nll += mx + std::log(sum) - z[tk[i + 1]];
                    ++cnt;
                }
            }
            printf("  %-36s %5d tokens  NLL %.4f  ppl %.3f\n", files[fi].c_str(), n, nll / cnt, std::exp(nll / cnt));
            nll_all += nll;
            cnt_all += cnt;
        }
        printf("  mean NLL %.4f  ppl %.3f\n", nll_all / cnt_all, std::exp(nll_all / cnt_all));
        if (!ref.empty()) {
            size_t same = 0, total = std::min(ref.size(), mine.size());
            for (size_t i = 0; i < total; ++i) same += ref[i] == mine[i];
            printf("  top-1 equal to the reference run at %.2f %% of %zu positions\n", 100.0 * same / total, total);
        }
        if (!out_arg.empty()) std::ofstream(out_arg, std::ios::binary).write((const char *) mine.data(), (std::streamsize) (mine.size() * 4));
        return 0;
    } catch (const std::exception & e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
