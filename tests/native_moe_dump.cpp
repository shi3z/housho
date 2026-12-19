// Dump what the native CPU reference routes and computes in the expert blocks of a text:
//   <out>.experts   int32 [positions][layers][k]   chosen experts, in order of weight
//   <out>.margins   float32 [positions][layers]    router logit gap between the last chosen and the first left out
//   <out>.l<L>.{ffn_in,router_logits,moe_out}  float32 [positions][...]  of one layer (--layer L)
// Used to measure the real distribution of tokens over experts and as the reference for
// the GPU expert block. Native code only.
//
//   native_moe_dump model.gguf tokens.txt out_prefix [--tokens N] [--layer L] [--hidden N]
#include "housho/native/qwen38.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

using namespace housho::native;

int main(int argc, char ** argv) {
    if (argc < 4) return 2;
    int N = 1 << 30, layer = 0, n_hidden = 0;
    bool f16_cache = false;
    for (int i = 4; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--tokens") N = atoi(argv[++i]);
        else if (a == "--layer") layer = atoi(argv[++i]);
        else if (a == "--hidden") n_hidden = atoi(argv[++i]);
        else if (a == "--f16-cache") f16_cache = true;
    }
    std::vector<int32_t> toks;
    {
        std::ifstream f(argv[2]);
        int t;
        while (f >> t && (int) toks.size() < N) toks.push_back(t);
    }
    QwenRef ref(argv[1]);
    const QwenConfig & c = ref.config();
    ref.f16_cache = f16_cache; // attention K/V and indexer keys stored as float16, as the GPU engine stores them
    const std::string out = argv[3], lp = out + ".l" + std::to_string(layer);
    std::ofstream fe(out + ".experts", std::ios::binary), fm(out + ".margins", std::ios::binary);
    std::ofstream fi(lp + ".ffn_in", std::ios::binary), fr(lp + ".router_logits", std::ios::binary), fo(lp + ".moe_out", std::ios::binary);
    // <out>.hidden  float32 [positions][n_hidden][streams*d]: residual after each of the first n_hidden layers
    std::ofstream fh;
    if (n_hidden > 0) fh.open(out + ".hidden", std::ios::binary);
    // <out>.attended  int32 records, per position and attention layer below n_hidden: count, then the positions
    std::ofstream fa;
    if (n_hidden > 0) fa.open(out + ".attended", std::ios::binary);
    QwenState st = ref.new_state();
    std::vector<float> logits(c.n_vocab);
    for (size_t p = 0; p < toks.size(); ++p) {
        QwenTrace tr;
        tr.debug_layer = layer;
        ref.step(st, toks[p], logits.data(), &tr);
        for (int il = 0; il < c.n_layer; ++il) fe.write((const char *) tr.experts[il].data(), tr.experts[il].size() * 4);
        fm.write((const char *) tr.router_margin.data(), tr.router_margin.size() * 4);
        auto w = [&](std::ofstream & f, const char * k) { f.write((const char *) tr.debug[k].data(), tr.debug[k].size() * 4); };
        for (int il = 0; il < n_hidden; ++il) fh.write((const char *) tr.hidden[il].data(), tr.hidden[il].size() * 4);
        for (int il = 0; il < n_hidden; ++il)
            if (!c.is_recurrent[il]) {
                const int32_t cnt = (int32_t) tr.attended[il].size();
                fa.write((const char *) &cnt, 4);
                fa.write((const char *) tr.attended[il].data(), (size_t) cnt * 4);
            }
        w(fi, "ffn_in");
        w(fr, "router_logits");
        w(fo, "moe_out");
        if (p % 64 == 0) fprintf(stderr, "%zu/%zu\n", p, toks.size());
    }
    return 0;
}
