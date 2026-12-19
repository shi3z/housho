// Test helper: tokenizes a text file with the reference backend's tokenizer and prints
// the token ids, one per line. The native engine has no tokenizer yet; this tool is the
// only place where the backend is used to prepare inputs for native-only experiments.
//   ref_tokenize model.gguf text.txt [max_tokens] > tokens.txt
#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <vector>
int main(int argc, char ** argv) {
    if (argc < 3) return 2;
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    llama_model * m = llama_model_load_from_file(argv[1], mp);
    if (!m) return 1;
    std::ifstream f(argv[2]);
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string text = ss.str();
    std::vector<llama_token> t(text.size() + 16);
    const int n = llama_tokenize(llama_model_get_vocab(m), text.data(), (int) text.size(), t.data(), (int) t.size(), true, getenv("REF_PARSE_SPECIAL") != nullptr);
    const int lim = argc > 3 ? atoi(argv[3]) : n;
    for (int i = 0; i < n && i < lim; ++i) printf("%d\n", t[i]);
    fprintf(stderr, "%d tokens\n", n);
    return 0;
}
