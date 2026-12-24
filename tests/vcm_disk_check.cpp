// Disk tier of the positional memory: a context whose pages went GPU -> pinned host memory -> file and came back
// continues with bit-identical logits, and nothing of it is evaluated again.
//
//   vcm_disk_check <model.gguf>      (sets its own small tiers: 1 GiB on the GPU, 1 GiB of host memory, 8 GiB of file)
//
// Two private copies of one evaluated context (same positions, same recurrent state). Both sample 48 tokens in two
// parts with one seed. A does both parts at once: the reference. B does the first part, then waits while other
// contexts fill the GPU pool and the host tier, which pushes B's pages to the file and its recurrent state to host
// memory; then B does the second part. Tokens (sampler state) and all logits (KV, recurrent state) must be equal. Deterministic scheduling (one context per pass), so the comparison
// is exact. Exit status 0 only if every check passed.
#include "housho/engine.h"
#include "housho/scheduler.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace housho;

static double num(const std::string & j, const std::string & key) {
    const size_t at = j.find("\"" + key + "\":");
    return at == std::string::npos ? 0.0 : atof(j.c_str() + at + key.size() + 3);
}
static int fails = 0;
static void check(bool ok, const std::string & what) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    fails += !ok;
}

int main(int argc, char ** argv) {
    if (argc < 2) return 2;
    setenv("HOUSHO_NATIVE_KV_GIB", "1", 1);
    setenv("HOUSHO_KV_HOST_GIB", "1", 1);
    setenv("HOUSHO_KV_DISK_GIB", "8", 1);
    setenv("HOUSHO_KV_CHECK", "1", 1);                           // page bookkeeping invariants after every operation
    const int base_len = 6000, filler_len = 26000, n_fill = 3, k = 24;
    EngineConfig ec;
    ec.kv_unified = false;
    ec.quiet = true;
    ec.model_path = argv[1];
    ec.n_seq_max = 8;
    ec.n_ctx = 8 * 32768;
    Engine eng(ec);
    SchedConfig sc;
    sc.deterministic = true;
    sc.max_snapshots = 0;
    Scheduler sch(eng, sc);
    auto toks = [](int n, int salt) { std::vector<Token> v((size_t) n); for (int i = 0; i < n; ++i) v[(size_t) i] = 1000 + (int) (((long) i * 7919 + salt * 104729L) % 9000); return v; };
    GenParams pp;
    pp.max_tokens = 0;
    const CtxId base = sch.create();
    check(sch.generate(base, toks(base_len, 1), pp).get().reason != StopReason::Error, "initial context evaluated");
    const CtxId a = sch.create(base), b = sch.create(base);
    eng.privatize(sch.info(a).seq);
    eng.privatize(sch.info(b).seq);
    sch.release(base);
    // Sampled generation (temperature 0.8, one seed), in two parts: 24 tokens after a short prompt, then 24 more with
    // resume_sampler and no prompt, which continues the generator where it stood. All logits are captured.
    GenParams pg;
    pg.max_tokens = k;
    pg.temperature = 0.8f;
    pg.seed = 42;
    pg.capture_topk = -1;
    pg.ignore_eog = true;
    GenParams pr = pg;
    pr.resume_sampler = true;
    const std::vector<Token> probe = toks(40, 3);
    const GenResult ra1 = sch.generate(a, probe, pg).get();
    const Stats s0 = sch.stats();
    const GenResult ra2 = sch.generate(a, {}, pr).get();
    const Stats s1 = sch.stats();
    check(ra1.reason != StopReason::Error && ra2.reason != StopReason::Error && (int) ra2.capture.size() == k,
          "reference: two parts of " + std::to_string(ra1.tokens.size()) + " and " + std::to_string(ra2.tokens.size()) + " sampled tokens" + (ra2.error.empty() ? "" : ": " + ra2.error));
    sch.release(a);
    const GenResult rb1 = sch.generate(b, probe, pg).get();
    check(rb1.tokens == ra1.tokens, "first part on the second copy gives the same tokens (before any eviction)");
    // other contexts fill the GPU pool and the host tier: the second copy goes to host memory, then to the file
    const std::string x0 = eng.transfer_report();
    std::vector<CtxId> fill;
    for (int i = 0; i < n_fill; ++i) {
        fill.push_back(sch.create());
        const GenResult r = sch.generate(fill.back(), toks(filler_len, 10 + i), pp).get();
        check(r.reason != StopReason::Error, "filler context " + std::to_string(i + 1) + " evaluated" + (r.error.empty() ? "" : ": " + r.error));
    }
    // The engine keeps one recurrent-state buffer per sequence slot, so pressure alone never moves a state; the
    // explicit eviction (what the scheduler does to a parked context) sends this one to host memory.
    eng.evict(sch.info(b).seq);
    const std::string x1 = eng.transfer_report();
    check(num(x1, "pages_to_disk") - num(x0, "pages_to_disk") > 0, "pages went to the file (" + std::to_string((long) (num(x1, "pages_to_disk") - num(x0, "pages_to_disk"))) + ")");
    check(num(x1, "state_evictions") - num(x0, "state_evictions") > 0, "recurrent state left the GPU (" + std::to_string((long) (num(x1, "state_evictions") - num(x0, "state_evictions"))) + " evictions)");
    const Stats s2 = sch.stats();
    const GenResult rb2 = sch.generate(b, {}, pr).get();
    const Stats s3 = sch.stats();
    const std::string x2 = eng.transfer_report();
    check(rb2.reason != StopReason::Error && (int) rb2.capture.size() == k, "second part after the round trip: " + std::to_string(rb2.capture.size()) + " positions" + (rb2.error.empty() ? "" : ": " + rb2.error));
    check(num(x2, "pages_from_disk") - num(x1, "pages_from_disk") > 0, "its pages came back from the file (" + std::to_string((long) (num(x2, "pages_from_disk") - num(x1, "pages_from_disk"))) + ")");
    check(num(x2, "state_reloads") - num(x1, "state_reloads") > 0, "its recurrent state came back from host memory");
    check(s3.prefill_tokens - s2.prefill_tokens == s1.prefill_tokens - s0.prefill_tokens,
          "no prompt token was evaluated for the round trip (" + std::to_string(s3.prefill_tokens - s2.prefill_tokens) + " in the second part, " + std::to_string(s1.prefill_tokens - s0.prefill_tokens) + " in the reference)");
    check(rb2.tokens == ra2.tokens, "sampler state: the second part gives the same " + std::to_string(ra2.tokens.size()) + " sampled tokens as the reference");
    const GenResult & ra = ra2;
    const GenResult & rb = rb2;
    long diff = 0, cmp = 0;
    float worst = 0;
    for (size_t i = 0; i < ra.capture.size() && i < rb.capture.size(); ++i) {
        const auto & la = ra.capture[i].logits;
        const auto & lb = rb.capture[i].logits;
        if (la.size() != lb.size()) { diff++; continue; }
        for (size_t j = 0; j < la.size(); ++j) {
            cmp++;
            if (std::memcmp(&la[j], &lb[j], sizeof(float)) != 0) { diff++; worst = std::max(worst, std::fabs(la[j] - lb[j])); }
        }
    }
    check(cmp > 0 && diff == 0, "KV and recurrent state: logits bit-identical to the reference, " + std::to_string(cmp) + " values compared, " + std::to_string(diff) + " differ (largest difference " + std::to_string(worst) + ")");
    std::printf("transfer %s\n", x2.c_str());
    for (CtxId c : fill) sch.release(c);
    sch.release(b);
    std::printf(fails ? "%d FAILED\n" : "ALL PASSED\n", fails);
    return fails ? 1 : 0;
}
