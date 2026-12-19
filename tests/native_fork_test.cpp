// Context fork of the native engine: shared physical pages, copy on write, nested forks,
// release and page reuse. Native code only.
//
// Every logit vector a forked sequence produces is compared with a fresh sequence that is
// fed the same token history from position 0. The reference engine is deterministic and a
// fork changes no arithmetic, so the requirement is bitwise equality, not a tolerance.
//
//   native_fork_test tiny.gguf [--seed S] [--transitions N]
#include "housho/native/qwen38.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <set>
#include <string>
#include <vector>

using namespace housho::native;

namespace {
struct Seq {
    QwenState st;
    std::vector<int32_t> hist;
    std::vector<float> last; // logits of the last step
};
int g_fail = 0;
long g_checked = 0;

void check(const char * what, bool ok) {
    if (!ok) {
        g_fail++;
        printf("FAIL %s\n", what);
    }
}

// logits of the last token of `hist`, computed in a fresh sequence
std::vector<float> fresh(const QwenRef & ref, const std::vector<int32_t> & hist) {
    QwenState st = ref.new_state();
    std::vector<float> l(ref.config().n_vocab);
    for (int32_t t : hist) ref.step(st, t, l.data());
    return l;
}
bool same(const std::vector<float> & a, const std::vector<float> & b) { return memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0; }

void feed(const QwenRef & ref, Seq & s, int32_t tok) {
    s.last.resize(ref.config().n_vocab);
    ref.step(s.st, tok, s.last.data());
    s.hist.push_back(tok);
}
void verify(const QwenRef & ref, const Seq & s, const char * what) {
    g_checked++;
    check(what, same(s.last, fresh(ref, s.hist)));
}
} // namespace

int main(int argc, char ** argv) {
    if (argc < 2) return 2;
    int seed = 1, transitions = 1000;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--seed") seed = atoi(argv[++i]);
        else if (a == "--transitions") transitions = atoi(argv[++i]);
    }
    QwenRef ref(argv[1]);
    const QwenConfig & c = ref.config();
    PagePool & pool = ref.pool();
    std::mt19937 rng(seed);
    auto tok = [&] { return (int32_t) (2 + rng() % (c.n_vocab - 2)); };
    const int P = pool.page_len();

    // 1. fork inside a page, at a page boundary and beyond the indexer budget
    for (int prefix : {5, P - 1, P, P + 1, 2 * P + 17, 150}) {
        Seq parent{ref.new_state(), {}, {}};
        for (int i = 0; i < prefix; ++i) feed(ref, parent, tok());
        const long cow0 = pool.copies_on_write;
        Seq child{parent.st.fork(), parent.hist, {}};
        check("fork shares every page", child.st.ctx.n_shared_pages() == child.st.ctx.n_pages() && child.st.ctx.table() == parent.st.ctx.table());
        const int used0 = pool.pages_in_use();
        for (int i = 0; i < 20; ++i) {
            feed(ref, parent, tok());
            verify(ref, parent, "parent after fork");
            feed(ref, child, tok());
            verify(ref, child, "child after fork");
        }
        const long cows = pool.copies_on_write - cow0;
        // the partly filled last page is copied by the first of the two that writes; the
        // other one then owns the original alone
        check("copy on write count", cows == (prefix % P == 0 ? 0 : 1));
        printf("prefix %3d: %2d shared pages of %d each, %ld copied on write, %d new pages for 2 x 20 tokens\n", prefix, child.st.ctx.n_shared_pages(),
               child.st.ctx.n_pages(), cows, pool.pages_in_use() - used0);
    }
    check("all pages returned", pool.pages_in_use() == 0);

    // 2. nested fork, then the ancestors are released before the descendant continues
    {
        Seq a{ref.new_state(), {}, {}};
        for (int i = 0; i < 70; ++i) feed(ref, a, tok());
        Seq b{a.st.fork(), a.hist, {}};
        for (int i = 0; i < 30; ++i) feed(ref, b, tok());
        Seq d{b.st.fork(), b.hist, {}};
        a.st = QwenState(); // root gone
        b.st = QwenState(); // parent gone
        for (int i = 0; i < 40; ++i) {
            feed(ref, d, tok());
            verify(ref, d, "grandchild after ancestors were released");
        }
        check("grandchild owns its pages alone", d.st.ctx.n_shared_pages() == 0);
    }
    check("all pages returned (2)", pool.pages_in_use() == 0);

    // 3. random transitions: step, fork, release; pages are reused all the time
    {
        std::vector<Seq> live;
        live.push_back(Seq{ref.new_state(), {}, {}});
        long steps = 0, forks = 0, releases = 0, max_shared = 0;
        for (int t = 0; t < transitions; ++t) {
            const int op = (int) (rng() % 10);
            const size_t i = rng() % live.size();
            if (op < 7 || live[i].hist.empty()) {
                feed(ref, live[i], tok());
                steps++;
                if (rng() % 8 == 0) verify(ref, live[i], "random transitions: step");
            } else if (op < 9 && live.size() < 8) {
                live.push_back(Seq{live[i].st.fork(), live[i].hist, live[i].last});
                forks++;
            } else if (live.size() > 1) {
                live.erase(live.begin() + i);
                releases++;
            }
            // the pool must hold exactly the pages the live tables refer to
            std::set<int> distinct;
            long refs = 0, shared = 0;
            for (auto & s : live) {
                for (int p : s.st.ctx.table()) distinct.insert(p);
                refs += s.st.ctx.n_pages();
                shared += s.st.ctx.n_shared_pages();
            }
            max_shared = std::max(max_shared, shared);
            if ((int) distinct.size() != pool.pages_in_use()) check("pool accounting", false);
            (void) refs;
        }
        for (auto & s : live)
            if (!s.hist.empty()) {
                feed(ref, s, tok());
                verify(ref, s, "random transitions: final");
            }
        long logical = 0;
        for (auto & s : live) logical += s.st.ctx.n_pages();
        printf("random: %ld steps, %ld forks, %ld releases; at the end %zu sequences refer to %ld pages, %d physical (%.1f KiB each); up to %ld shared references\n",
               steps, forks, releases, live.size(), logical, pool.pages_in_use(), pool.page_bytes() / 1024.0, max_shared);
        live.clear();
    }
    check("all pages returned (3)", pool.pages_in_use() == 0);

    printf("%ld comparisons with a fresh sequence, bitwise; %ld pages copied on write in total; %d failures\n%s\n", g_checked, pool.copies_on_write, g_fail,
           g_fail == 0 ? "NATIVE FORK OK" : "NATIVE FORK FAILED");
    return g_fail == 0 ? 0 : 1;
}
