// Tokenizes a text file with the native tokenizer and prints the ids, one per line.
//   native_tokenize model.gguf text.txt [--special] [--roundtrip] [--bos] [--lines]
// --special: control tokens written in the text are parsed. --roundtrip: also checks that
// decoding the ids gives the bytes of the file back (exit code 3 otherwise). --bos: the text starts a sequence (a
// vocabulary that asks for a BOS token gets it in front). --lines: every line of the file (without its line break) is
// tokenized on its own; the ids of a line are printed on one line.
#include "housho/native/tokenizer.h"

#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

using namespace housho::native;

int main(int argc, char ** argv) {
    if (argc < 3) return 2;
    bool special = false, roundtrip = false, bos = false, lines = false;
    for (int a = 3; a < argc; ++a) {
        if (std::string(argv[a]) == "--special") special = true;
        if (std::string(argv[a]) == "--roundtrip") roundtrip = true;
        if (std::string(argv[a]) == "--bos") bos = true;
        if (std::string(argv[a]) == "--lines") lines = true;
    }
    Gguf g(argv[1]);
    Tokenizer tok(g);
    std::ifstream f(argv[2], std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string text = ss.str();
    if (lines) {
        for (size_t p = 0; p < text.size();) {
            size_t q = text.find('\n', p);
            if (q == std::string::npos) q = text.size();
            const std::vector<int32_t> ids = tok.encode(std::string_view(text).substr(p, q - p), special, bos);
            for (size_t i = 0; i < ids.size(); ++i) printf("%s%d", i ? " " : "", ids[i]);
            printf("\n");
            p = q + 1;
        }
        return 0;
    }
    const std::vector<int32_t> ids = tok.encode(text, special, bos);
    for (int32_t id : ids) printf("%d\n", id);
    fprintf(stderr, "%zu tokens\n", ids.size());
    if (roundtrip && tok.decode(bos && tok.add_bos() ? std::vector<int32_t>(ids.begin() + 1, ids.end()) : ids) != text) {
        fprintf(stderr, "decode(encode(text)) differs from the text\n");
        return 3;
    }
    return 0;
}
