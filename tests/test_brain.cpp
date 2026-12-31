// Unit tests for BrainVault (autonomous long-term Markdown memory vault):
//   - Slug normalization & path-traversal boundary validation
//   - Idempotent 16 starter principles seeding & principles.md / index.md deterministic rebuild
//   - CRUD, atomic persistence, [[wikilink]] resolution (full path, basename, #heading stripped)
//   - Lexical BM25 + 1-hop [[wikilink]] graph boost + outcome-linked telemetry weighting (no embeddings/vector DB)
//   - Stage 1 zero-token deterministic Auditor (orphaned, broken_link, verbose, redundant, stale, missing_path + early-exit)
//   - Native cross-session ruminate_scan over MemoryStore (segments.log) + session.json + ExperienceStore
//   - Structured 4-way reflection parser & apply_reflection routing (BRAIN/PRINCIPLE/RULE/BACKLOG)
//   - Evaluation freeze() refusing writes & preserving digest across reopen
//   - Independent auto_index / telemetry config toggles
// Runs purely on CPU; no model or GPU needed.
#include "housho/brain.h"
#include "housho/experience.h"
#include "housho/memory.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

using namespace housho;
namespace fs = std::filesystem;

static int failed = 0;
static void check(bool ok, const std::string & what) {
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    failed += !ok;
}

int main() {
    char tmpl[] = "/tmp/housho_brain_XXXXXX";
    const std::string root = mkdtemp(tmpl);
    const std::string vault_dir = root + "/brain";
    const std::string ws_dir = root + "/workspace";
    const std::string data_dir = root + "/serve-data";
    const std::string exp_dir = root + "/experience";
    fs::create_directories(ws_dir + "/src");
    std::ofstream(ws_dir + "/src/existing.cpp") << "int ok = 1;\n";

    // 1. Boundary validation & wikilink parsing
    check(BrainVault::normalize_slug("[[principles/Prove_It_Works#Section]]") == "principles/prove-it-works",
          "normalize_slug strips wikilink brackets, heading anchor, and lowercases");
    check(BrainVault::normalize_slug("brain/codebase/KV Cache.md") == "codebase/kv-cache",
          "normalize_slug strips brain/ prefix and .md suffix");
    check(!BrainVault::valid_slug("../escape") && !BrainVault::valid_slug("/abs/path") && !BrainVault::valid_slug("index"),
          "valid_slug rejects traversal, absolute paths, and reserved index");
    check(BrainVault::valid_slug("codebase/kv-ring-gotchas"), "valid_slug accepts clean topic slugs");
    const auto links = BrainVault::extract_wikilinks("See [[principles/prove-it-works#code]] and [[codebase/kv-ring|KV Ring]]");
    check(links.size() == 2 && links[0] == "principles/prove-it-works" && links[1] == "codebase/kv-ring",
          "extract_wikilinks extracts deduplicated normalized targets");

    std::string frozen_digest;
    {
        // 2. Idempotent seeding of 16 starter principles
        BrainConfig cfg;
        cfg.auto_index = true;
        cfg.telemetry = true;
        cfg.seed_principles = true;
        BrainVault v(vault_dir, cfg);
        const BrainStats st0 = v.stats();
        check(st0.principles == 16, "16 starter engineering principles seeded automatically");
        check(v.seed_starter_principles() == 0, "re-seeding starter principles is idempotent (0 newly created)");
        const std::string idx0 = v.read_index();
        check(idx0.find("[[principles/prove-it-works]]") != std::string::npos &&
              idx0.find("[[principles/encode-lessons-in-structure]]") != std::string::npos,
              "brain/index.md contains wikilinks to seeded principles");
        check(!v.rebuild_index(), "rebuild_index fast-exits (false) when disk matches index.md");
        const std::string idx_hash0 = v.index_digest();

        // 3. Write, read, wikilink resolution, auto-index & KV index_digest change
        std::string err;
        check(!v.write_note("../evil", "# Bad\n", "", &err), "write_note rejects path traversal");
        check(v.write_note("codebase/kv-ring",
                           "# KV Ring Buffer Gotchas\n\n"
                           "- Sliding window layers wrap at 2048 tokens; see `src/existing.cpp` and `src/removed_old.cpp`.\n"
                           "- Always verify with [[codebase/kv-verify-steps]] and [[principles/prove-it-works]].\n",
                           "sess-1", &err),
              "write_note creates codebase/kv-ring");
        check(v.write_note("codebase/kv-verify-steps",
                           "# KV Verification Steps\n\n"
                           "- Run unit checks on cold and hot buffers before claiming equivalence.\n"
                           "- Inspect actual logits rather than proxies.\n",
                           "sess-1", &err),
              "write_note creates linked note codebase/kv-verify-steps");
        check(v.index_digest() != idx_hash0, "index_digest changes when new notes are added (KV prefix cache invalidation signal)");

        BrainNote n;
        check(v.read_note("kv-ring", &n, true, "sess-2") && n.slug == "codebase/kv-ring" && n.links.size() == 2,
              "read_note resolves unambiguous basename wikilink and parses links");
        check(v.read_note("[[principles/prove-it-works#Code]]", &n, true, "sess-2") && n.slug == "principles/prove-it-works",
              "read_note resolves bracketed wikilink with heading anchor");

        // 4. Lexical BM25 + 1-hop wikilink boost + outcome-linked telemetry weighting
        const auto h1 = v.search("sliding window wrap 2048", 5, "codebase");
        check(h1.size() == 2 && h1[0].slug == "codebase/kv-ring" && h1[1].slug == "codebase/kv-verify-steps",
              "BM25 matches primary note and 1-hop [[wikilink]] boost surfaces linked verification note");

        // Test outcome telemetry ranking boost between two otherwise identical notes
        check(v.write_note("codebase/retry-alpha", "# Retry Alpha\n\n- Backoff strategy for transient socket timeout.\n", "s1"),
              "write retry-alpha");
        check(v.write_note("codebase/retry-beta", "# Retry Beta\n\n- Backoff strategy for transient socket timeout.\n", "s1"),
              "write retry-beta");
        for (int i = 0; i < 4; ++i) v.record_session_outcome({"codebase/retry-beta"}, "verified");
        for (int i = 0; i < 3; ++i) v.record_session_outcome({"codebase/retry-alpha"}, "failed");
        const auto h2 = v.search("backoff strategy transient socket timeout", 4, "codebase");
        check(h2.size() >= 2 && h2[0].slug == "codebase/retry-beta" && h2[0].verified == 4,
              "outcome-linked telemetry boosts verified note above repeatedly failing note");

        // 5. Stage 1 zero-token deterministic Auditor (all 6 categories + early-exit gate)
        // Add a verbose note (>50 lines) with a broken link, plus an orphaned file bypassing index
        std::string verbose_body = "# Verbose Dump\n\n- References [[codebase/does-not-exist]].\n";
        for (int i = 0; i < 55; ++i) verbose_body += "- line " + std::to_string(i) + " filler text\n";
        check(v.write_note("codebase/verbose-note", verbose_body, "s1"), "write verbose note");
        std::ofstream(vault_dir + "/codebase/unindexed-orphan.md") << "# Orphan Note\n\n- Created outside auto-index.\n";

        const BrainAuditReport aud = v.audit(ws_dir, 5);
        check(aud.orphaned >= 1, "audit detects orphaned note not linked in index.md");
        check(aud.broken_links >= 1, "audit detects broken [[wikilink]]");
        check(aud.verbose >= 1, "audit detects verbose note (>50 lines)");
        check(aud.redundant >= 1, "audit detects high-Jaccard redundant pair (retry-alpha vs retry-beta)");
        check(aud.stale >= 1, "audit detects stale/repeatedly-failing note");
        check(aud.missing_paths >= 1, "audit detects missing workspace path (`src/removed_old.cpp`)");
        check(!aud.early_exit, "audit opens LLM review gate when flagged items >= threshold (3)");

        // Clean up orphan via rebuild_index & delete noisy notes to verify early-exit gate closes
        check(v.rebuild_index(), "rebuild_index detects disk drift and re-indexes orphan");
        check(v.delete_note("codebase/unindexed-orphan") && v.delete_note("codebase/verbose-note") &&
              v.delete_note("codebase/retry-alpha") && v.delete_note("codebase/kv-ring"),
              "delete_note removes notes and updates index.md");
        const BrainAuditReport aud2 = v.audit(ws_dir, 100);
        check(aud2.early_exit, "audit triggers early-exit gate when <3 actionable items remain");

        // 6. Native cross-session ruminate_scan over MemoryStore + session.json + ExperienceStore
        for (int s = 1; s <= 2; ++s) {
            const std::string sdir = data_dir + "/sess" + std::to_string(s);
            fs::create_directories(sdir + "/memory");
            MemoryStore ms(sdir + "/memory");
            ms.write(Kind::Error, 1, 0, 0, "CUDA error 700: illegal memory access at address 0x7f00123" + std::to_string(s));
            ms.write(Kind::User, 1, 0, 0, "Don't use pgrep -f inside bash -c; read the pid file instead");
            std::ofstream(sdir + "/session.json") << R"({"id":"sess)" << s << R"(","result":{"errors":["ninja: build stopped: missing header foo.h"]}})";
        }
        ExperienceStore exp(exp_dir);
        for (int i = 0; i < 2; ++i) {
            Experience e;
            e.source = "t" + std::to_string(i);
            e.errors = {"sqlite3.DatabaseError: database disk image is malformed"};
            exp.add(e);
        }
        const RuminateReport rum = v.ruminate_scan(data_dir, &exp, 2);
        check(rum.sessions_scanned == 2 && rum.experiences_scanned == 2,
              "ruminate_scan scans MemoryStore segments, session.json, and ExperienceStore");
        bool saw_cuda = false, saw_corr = false, saw_sqlite = false;
        for (const auto & p : rum.patterns) {
            if (p.kind == "error" && p.sample.find("CUDA error") != std::string::npos && p.count == 2) saw_cuda = true;
            if (p.kind == "correction" && p.sample.find("pgrep") != std::string::npos && p.count == 2) saw_corr = true;
            if (p.kind == "error" && p.sample.find("sqlite3") != std::string::npos && p.count == 2) saw_sqlite = true;
        }
        check(saw_cuda && saw_corr && saw_sqlite,
              "ruminate_scan groups normalized recurring errors, user corrections, and experience failures across sessions");

        // 7. Structured 4-way reflection parser & routing (BRAIN / PRINCIPLE / RULE / BACKLOG)
        const std::string mock_reflect =
            "ITEM\nROUTE: RULE\nSLUG: pid-file-rollback\nCONTENT:\n# PID File Rollback\n- Never use pgrep -f inside bash -c; read PID file.\nEND_ITEM\n"
            "ITEM\nROUTE: PRINCIPLE\nSLUG: verify-after-restart\nCONTENT:\n# Verify After Restart\n- Inspect /proc/PID/environ after restart.\nEND_ITEM\n"
            "ITEM\nROUTE: BACKLOG\nSLUG: multi-host-watchdog\nCONTENT:\n# Multi-Host Watchdog\n- Add off-host heartbeat monitor.\nEND_ITEM\n";
        const auto acts = BrainVault::parse_reflection(mock_reflect);
        check(acts.size() == 3 && acts[0].slug == "rules/pid-file-rollback" &&
              acts[1].slug == "principles/verify-after-restart" && acts[2].slug == "backlog/multi-host-watchdog",
              "parse_reflection enforces 4-way section routing (rules/, principles/, backlog/)");
        const auto written = v.apply_reflection(acts, "sess-reflect");
        check(written.size() == 3, "apply_reflection writes all 3 routed notes");
        check(v.read_principles_index().find("[[principles/verify-after-restart]]") != std::string::npos,
              "new learned principle automatically added to brain/principles.md");
        check(v.read_index().find("[[rules/pid-file-rollback]]") != std::string::npos &&
              v.read_index().find("[[backlog/multi-host-watchdog]]") != std::string::npos,
              "brain/index.md automatically updated with new sections (Rules, Backlog)");

        // 8. Evaluation freeze() refuses mutations & preserves digest
        frozen_digest = v.freeze();
        check(v.frozen(), "freeze marks vault frozen");
        check(!v.write_note("codebase/after-freeze", "# Nope\n"), "frozen vault refuses write_note");
        check(!v.delete_note("rules/pid-file-rollback"), "frozen vault refuses delete_note");
        check(v.digest() == frozen_digest, "digest unchanged after refused writes/deletes");
    }

    // 9. Reopen persistence check
    {
        BrainConfig cfg;
        cfg.auto_index = false;
        cfg.telemetry = true;
        BrainVault v2(vault_dir, cfg);
        check(v2.frozen() && v2.digest() == frozen_digest, "reopened vault preserves frozen state and exact digest");
        BrainNote n;
        check(v2.read_note("rules/pid-file-rollback", &n, false) && n.title == "PID File Rollback",
              "notes survive disk round-trip");
    }

    // 10. Independent auto_index=false toggle test
    {
        const std::string dir_no_idx = root + "/brain_no_idx";
        BrainConfig cfg;
        cfg.auto_index = false;
        cfg.telemetry = false;
        BrainVault v3(dir_no_idx, cfg);
        check(v3.write_note("codebase/solo", "# Solo\n- test\n"), "write_note works with auto_index=false, telemetry=false");
        check(v3.read_index().empty(), "auto_index=false leaves index.md untouched (independent toggle)");
        check(!fs::exists(dir_no_idx + "/.brain_meta.json"), "telemetry=false writes no metadata file (independent toggle)");
    }

    fs::remove_all(root);
    std::printf(failed ? "FAILED (%d)\n" : "ALL PASSED\n", failed);
    return failed != 0;
}
