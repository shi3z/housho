// Minimal reproduction of the VCM3 engine check failure of 2026-12-23 ("no recurrent state buffer can be freed").
//
// State just before the failure: every state buffer is in use; a sequence of the step (C) shares its buffer with
// a sequence outside the step (A), as after a fork or after the scheduler moved a sequence to another id (a copy,
// with the source removed one pass later); the other buffers belong to sequences of the step. C needs a private
// copy before its state is updated, no buffer is free, and the only state that may leave is A's, whose eviction
// frees nothing because C still holds the buffer.
//
// Two engines run the same operations: a reference with a state buffer per slot, and one with two buffers for
// four slots. Logits must be equal bitwise after every step. With HOUSHO_STATE_SHARER_FIX=0 the engine behaves
// as before the fix and the test is expected to end with "REPRODUCED" (exit code 3).
//
//   vcm3_share_check <model.gguf> [--layers 4]
#include "housho/native/cuda/model.h"
#include "housho/native/gguf.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

using namespace housho::native;
using namespace housho::native::cuda;

int main(int argc, char ** argv) {
    if (argc < 2) return 2;
    setvbuf(stdout, nullptr, _IOLBF, 0);
    int layers = 4;
    for (int i = 2; i + 1 < argc; i += 2) {
        if (std::string(argv[i]) == "--layers") layers = atoi(argv[i + 1]); else return 2;
    }
    int bad = 0, steps = 0;
    std::string stage = "load";
    try {
        Gguf g(argv[1]);
        EngineOptions ro;
        ro.max_tokens = 64;
        ro.n_slots = 4;
        ro.max_positions = 256;
        ro.kv_pages = 4 * 5 + 8;
        ro.max_outputs = 4;
        ro.n_layers = layers;
        EngineOptions to = ro;
        to.n_state_bufs = 2;
        to.state_evict_alone = true;
        QwenGpu ref(g, ro), tst(g, to);
        std::printf("state buffers: reference %d, tested %d; state %.1f MiB\n", ref.state_bufs(), tst.state_bufs(), tst.state_bytes() / 1048576.0);
        unsigned x = 12345;
        auto tok = [&] { x = x * 1664525u + 1013904223u; return (int32_t) (1000 + (x >> 8) % 50000); };
        auto step = [&](const std::vector<int> & slots_of_rows, const char * what) {
            stage = what;
            std::vector<int32_t> t;
            for (size_t i = 0; i < slots_of_rows.size(); ++i) t.push_back(tok());
            std::vector<char> want(t.size(), 0);                 // logits of the last token of every slot's run
            for (size_t i = 0; i < t.size(); ++i) want[i] = i + 1 == t.size() || slots_of_rows[i + 1] != slots_of_rows[i];
            std::vector<int32_t> am_r, am_t;
            std::vector<float> lr, lt;
            ref.decode(t, slots_of_rows, want, &am_r, &lr);
            tst.decode(t, slots_of_rows, want, &am_t, &lt);
            ref.synchronize(), tst.synchronize();
            const bool same = lr.size() == lt.size() && !lr.empty() && std::memcmp(lr.data(), lt.data(), lr.size() * sizeof(float)) == 0 && am_r == am_t;
            ++steps;
            if (!same) ++bad;
            std::printf("%-58s rows %zu logits %s | free buffers %d, resident", what, t.size(), same ? "equal" : "DIFFER", tst.state_buffers_free());
            for (int s = 0; s < 4; ++s) std::printf(" %d:%s", s, tst.resident(s) ? "gpu" : tst.on_host(s) ? "host" : "-");
            std::printf("\n");
        };
        step(std::vector<int>(20, 0), "A (slot 0): 20 tokens");
        step(std::vector<int>(20, 1), "B (slot 1): 20 tokens");
        stage = "fork";
        ref.fork(0, 2), tst.fork(0, 2);
        std::printf("fork 0 -> 2: C shares A's buffer; free buffers %d\n", tst.state_buffers_free());
        step({1, 2}, "step of B and C; A outside, shares C's buffer");      // the failing state
        step({0, 1}, "step of A and B (A comes back from the host)");
        step({2, 0}, "step of C and A");
        stage = "fork";
        ref.release(0), tst.release(0);
        ref.fork(2, 3), tst.fork(2, 3);
        ref.fork(2, 0), tst.fork(2, 0);
        std::printf("release 0, fork 2 -> 3, fork 2 -> 0: three slots on one buffer; free buffers %d\n", tst.state_buffers_free());
        step({1, 3}, "step of B and D; A and C outside, both share D's");
        step({0, 2}, "step of A and C");
        step({3, 1}, "step of D and B");
        const StateStats & st = tst.state_stats();
        std::printf("tested engine: state evictions %ld, reloads %ld, private copies %ld, forks %ld\n", st.evictions, st.reloads, st.private_copies, st.forks);
    } catch (const std::exception & e) {
        std::printf("exception at '%s': %s\n", stage.c_str(), e.what());
        if (std::strstr(e.what(), "no recurrent state buffer can be freed")) { std::printf("REPRODUCED\n"); return 3; }
        return 1;
    }
    std::printf("%s: %d steps, %d with different logits\n", bad ? "FAILED" : "PASSED", steps, bad);
    return bad ? 1 : 0;
}
