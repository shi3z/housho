// Tokenizes a text file with the native tokenizer and prints the ids, one per line.
//   native_tokenize model.gguf text.txt [--special] [--roundtrip]
// --special: control tokens written in the text are parsed. --roundtrip: also checks that
// decoding the ids gives the bytes of the file back (exit code 3 otherwise).
#include "housho/native/tokenizer.h"

#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

using namespace housho::native;

int main(int argc, char ** argv) {
    if (argc < 3) return 2;
    bool special = false, roundtrip = false;
    for (int a = 3; a < argc; ++a) {
        if (std::string(argv[a]) == "--special") special = true;
        if (std::string(argv[a]) == "--roundtrip") roundtrip = true;
    }
    Gguf g(argv[1]);
    Tokenizer tok(g);
    std::ifstream f(argv[2], std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string text = ss.str();
    const std::vector<int32_t> ids = tok.encode(text, special);
    for (int32_t id : ids) printf("%d\n", id);
    fprintf(stderr, "%zu tokens\n", ids.size());
    if (roundtrip && tok.decode(ids) != text) {
        fprintf(stderr, "decode(encode(text)) differs from the text\n");
        return 3;
    }
    return 0;
}
