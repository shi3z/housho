// Task-level probe of a state format: long-context retrieval and multi-hop questions with
// known answers, answered greedily by the whole model on the native engine.
//
//   native_cuda_quality_probe model.gguf [--cases 40] [--facts 200] [--seed 1] [--batch 8] [--out answers.tsv]
//
// A case is a list of --facts synthetic records ("<name> has badge number <5 digits>.",
// "<name> reports to <name>.", "<name> works in room <3 digits>.") in random order and a
// question about one of them:
//   retrieval   badge number of a named employee
//   two-hop     badge number of the person a named employee reports to
//   three-hop   room of the person that the manager of a named employee reports to
// The answer is a number, checked exactly against the first number the model prints.
// Run once with HOUSHO_GDN_STATE=f32 and once with f16 and compare (two engines do not fit
// in the card together); --out writes one line per case so the runs can be diffed.
#include "housho/native/cuda/model.h"
#include "housho/native/gguf.h"
#include "housho/native/tokenizer.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace housho::native;
using namespace housho::native::cuda;

struct Case {
    int kind;
    std::string prompt, answer, got;
    std::vector<int32_t> tokens;
};

static std::string make_name(std::mt19937 & rng) {
    static const char * a[] = {"Ta", "Ro", "Mi", "Ke", "Su", "Va", "Lo", "Be", "Di", "Ha", "Jo", "Ne", "Pi", "Qu", "Zu", "Fe"};
    static const char * b[] = {"vin", "ska", "ral", "dor", "men", "lix", "tor", "nia", "bek", "sun", "gar", "wen", "pol", "rim", "cas", "duv"};
    auto part = [&] { return std::string(a[rng() % 16]) + b[rng() % 16]; };
    return part() + " " + part() + b[rng() % 16];
}

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s model.gguf [--cases N] [--facts K] [--seed S] [--batch B] [--out file]\n", argv[0]); return 2; }
    int n_cases = 40, n_facts = 200, seed = 1, batch = 8;
    std::string out_path;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--cases" && i + 1 < argc) n_cases = atoi(argv[++i]);
        else if (a == "--facts" && i + 1 < argc) n_facts = atoi(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed = atoi(argv[++i]);
        else if (a == "--batch" && i + 1 < argc) batch = atoi(argv[++i]);
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else { fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    Gguf g(argv[1]);
    Tokenizer tok(g);
    static const char * KIND[] = {"retrieval", "two-hop", "three-hop"};

    std::mt19937 rng(seed);
    std::vector<Case> cases(n_cases);
    size_t max_len = 0;
    for (int ci = 0; ci < n_cases; ++ci) {
        Case & c = cases[ci];
        c.kind = ci % 3;
        const int P = std::max(8, n_facts / 3); // people; three records each
        std::vector<std::string> name;
        while ((int) name.size() < P) {
            std::string n = make_name(rng);
            if (std::find(name.begin(), name.end(), n) == name.end()) name.push_back(n);
        }
        std::vector<int> badge(P), room(P), boss(P);
        for (int p = 0; p < P; ++p) {
            badge[p] = 10000 + rng() % 90000, room[p] = 100 + rng() % 900;
            do boss[p] = rng() % P; while (boss[p] == p);
        }
        std::vector<std::string> lines;
        for (int p = 0; p < P; ++p) {
            lines.push_back(name[p] + " has badge number " + std::to_string(badge[p]) + ".");
            lines.push_back(name[p] + " reports to " + name[boss[p]] + ".");
            lines.push_back(name[p] + " works in room " + std::to_string(room[p]) + ".");
        }
        std::shuffle(lines.begin(), lines.end(), rng);
        const int q = rng() % P;
        std::string question;
        if (c.kind == 0) question = "What is the badge number of " + name[q] + "?", c.answer = std::to_string(badge[q]);
        else if (c.kind == 1) question = "What is the badge number of the person " + name[q] + " reports to?", c.answer = std::to_string(badge[boss[q]]);
        else question = "In which room does the manager of the manager of " + name[q] + " work?", c.answer = std::to_string(room[boss[boss[q]]]);
        std::string user = "Company records:\n";
        for (auto & l : lines) user += l + "\n";
        user += "\n" + question + " Answer with the number only.";
        ChatOptions co;
        co.enable_thinking = 0;
        c.prompt = render_chat({{"user", user, "", {}}}, co);
        c.tokens = tok.encode(c.prompt, true);
        max_len = std::max(max_len, c.tokens.size());
    }
    const int kGen = 24, kRun = 128;
    EngineOptions eo;
    eo.max_tokens = batch * kRun, eo.n_slots = batch, eo.max_positions = (int) max_len + kGen + 8;
    eo.kv_pages = batch * ((eo.max_positions + 63) / 64 + 1) + 8, eo.max_outputs = batch;
    QwenGpu gpu(g, eo);
    printf("state: %s; %d cases, %d records each, prompts up to %zu tokens, seed %d\n", gpu.state_is_f16() ? "float16 matrices" : "float32 matrices", n_cases,
           3 * std::max(8, n_facts / 3), max_len, seed);
    fflush(stdout);

    const int im_end = tok.id_of("<|im_end|>"), eot = tok.id_of("<|endoftext|>");
    auto t0 = std::chrono::steady_clock::now();
    for (int base = 0; base < n_cases; base += batch) {
        const int B = std::min(batch, n_cases - base);
        std::vector<size_t> fed(B, 0);
        std::vector<int32_t> last(B, -1);
        std::vector<std::vector<int32_t>> gen(B);
        std::vector<char> done(B, 0);
        for (;;) {
            std::vector<int32_t> tokens, am;
            std::vector<int> slots, who;
            std::vector<char> want;
            for (int b = 0; b < B; ++b) {
                if (done[b]) continue;
                const Case & c = cases[base + b];
                if (fed[b] < c.tokens.size()) {
                    const size_t n = std::min<size_t>(kRun, c.tokens.size() - fed[b]);
                    for (size_t k = 0; k < n; ++k) {
                        tokens.push_back(c.tokens[fed[b] + k]), slots.push_back(b);
                        want.push_back(fed[b] + k + 1 == c.tokens.size());
                    }
                    fed[b] += n;
                    if (fed[b] == c.tokens.size()) who.push_back(b);
                } else {
                    tokens.push_back(last[b]), slots.push_back(b), want.push_back(1), who.push_back(b);
                }
            }
            if (tokens.empty()) break;
            gpu.decode(tokens, slots, want, &am);
            for (size_t k = 0; k < who.size(); ++k) {
                const int b = who[k];
                last[b] = am[k];
                if (am[k] == im_end || am[k] == eot || (int) gen[b].size() >= kGen) done[b] = 1;
                else gen[b].push_back(am[k]);
            }
        }
        for (int b = 0; b < B; ++b) {
            cases[base + b].got = tok.decode(gen[b], false);
            gpu.release(b);
        }
    }
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    int ok[3] = {0, 0, 0}, n[3] = {0, 0, 0};
    FILE * f = out_path.empty() ? nullptr : fopen(out_path.c_str(), "w");
    for (int ci = 0; ci < n_cases; ++ci) {
        Case & c = cases[ci];
        std::string first;
        for (char ch : c.got) {
            if (ch >= '0' && ch <= '9') first += ch;
            else if (!first.empty()) break;
        }
        const bool good = first == c.answer;
        ok[c.kind] += good, n[c.kind]++;
        std::string flat = c.got;
        for (char & ch : flat) if (ch == '\n' || ch == '\t') ch = ' ';
        if (f) fprintf(f, "%d\t%s\t%s\t%d\t%s\n", ci, KIND[c.kind], c.answer.c_str(), (int) good, flat.c_str());
    }
    if (f) fclose(f);
    for (int k = 0; k < 3; ++k) printf("  %-10s %d / %d correct\n", KIND[k], ok[k], n[k]);
    printf("  total      %d / %d correct, %.1f s\n", ok[0] + ok[1] + ok[2], n_cases, secs);
    return 0;
}
