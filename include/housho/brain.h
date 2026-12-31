// Autonomous long-term memory vault (BrainVault): an Obsidian-compatible Markdown knowledge graph on disk
// integrated with HOUSHO's native runtime, KV prefix sharing, MemoryStore, and ExperienceStore.
//
// Design principles:
//   - Plain Markdown files (one topic per file, [[wikilink]] indexes, no frontmatter, browsable in Obsidian)
//   - Pure lexical BM25 + 1-hop [[wikilink]] boost + outcome-linked telemetry weighting (no embeddings, no vector DB)
//   - Deterministic zero-token auto-indexing (brain/index.md & brain/principles.md), idempotent & atomic on disk
//   - Two-stage meditate audit: zero-token structural Auditor + early-exit gate before invoking local LLM Reviewer
//   - Native ruminate scanner over HOUSHO's own archived MemoryStore (segments.log), session.json & ExperienceStore
//   - Strict freeze() + FNV-1a digest for clean, uncontaminated evaluations
//   - Every capability is independently toggleable and defaults to OFF so normal chat latency is unchanged.
#pragma once

#include "housho/experience.h"
#include "housho/memory.h"

#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace housho {

struct BrainConfig {
    bool auto_index = true;              // rebuild brain/index.md deterministically on write/delete (0 LLM tokens)
    bool telemetry = true;               // track note reads & verified/failed outcome correlation in .brain_meta.json
    bool seed_principles = false;        // idempotently seed the 16 starter engineering principles on open
    int  max_note_lines = 50;            // soft line cap checked by deterministic audit()
    int  audit_early_exit = 3;           // skip LLM review in meditate when actionable audit items < this threshold
};

struct BrainNote {
    std::string slug;                    // e.g. "principles/prove-it-works", "codebase/kv-gotchas"
    std::string title;                   // extracted from first "# Heading" or derived from slug
    std::string section;                 // top-level directory ("principles", "codebase", "rules", "plans", "backlog", "")
    std::string content;                 // raw markdown body
    std::vector<std::string> links;      // normalized [[wikilink]] targets found in content
    int lines = 0;
    int64_t mtime_ms = 0;
};

struct BrainNoteMeta {
    uint64_t reads = 0;
    uint64_t sessions_used = 0;
    uint64_t verified_outcomes = 0;
    uint64_t failed_outcomes = 0;
    int64_t  last_read_ms = 0;
    int64_t  updated_ms = 0;
    std::string source_session;
};

struct BrainHit {
    std::string slug;
    std::string title;
    std::string snippet;
    double score = 0;
    uint64_t reads = 0;
    uint64_t verified = 0;
    uint64_t failed = 0;
};

struct BrainAuditItem {
    std::string slug;
    std::string category;                // orphaned | broken_link | verbose | redundant | stale | missing_path
    std::string reason;
    std::string action;                  // index | fix_link | condense | merge | prune | update
};

struct BrainAuditReport {
    int total_notes = 0;
    int orphaned = 0, broken_links = 0, verbose = 0, redundant = 0, stale = 0, missing_paths = 0;
    bool early_exit = false;
    std::vector<BrainAuditItem> items;
    std::string render() const;
};

struct RuminatePattern {
    std::string kind;                    // error | correction | tool_failure | lesson
    std::string signature;
    std::string sample;
    int count = 0;                       // distinct sessions where this pattern appeared
    std::vector<std::string> sessions;
    bool already_in_brain = false;
};

struct RuminateReport {
    int sessions_scanned = 0;
    int experiences_scanned = 0;
    std::vector<RuminatePattern> patterns;
    std::string render() const;
};

struct ReflectionAction {
    std::string route;                   // BRAIN | PRINCIPLE | RULE | BACKLOG
    std::string slug;
    std::string content;
};

struct BrainStats {
    size_t notes = 0, principles = 0, codebase = 0, rules = 0, plans = 0, backlog = 0, other = 0;
    uint64_t total_reads = 0, total_writes = 0, total_deletes = 0, index_rebuilds = 0;
    bool frozen = false;
    std::string digest;
    std::string index_digest;
};

class BrainVault {
public:
    explicit BrainVault(const std::string & dir, BrainConfig cfg = {});

    const std::string & dir() const { return dir_; }
    const BrainConfig & config() const { return cfg_; }

    // Slug validation & wikilink helpers (pure functions — boundary discipline)
    static std::string normalize_slug(const std::string & raw);
    static bool valid_slug(const std::string & slug);
    static std::vector<std::string> extract_wikilinks(const std::string & md);

    // Starter principles (16 principles from brainmaxxing, idempotent — never overwrites existing files)
    int seed_starter_principles();

    // CRUD (atomic on disk, thread-safe, serialized mutations)
    bool write_note(const std::string & raw_slug, const std::string & content,
                    const std::string & source_session = "", std::string * err = nullptr);
    bool delete_note(const std::string & raw_slug, std::string * err = nullptr);
    bool read_note(const std::string & raw_slug, BrainNote * out,
                   bool record_read = true, const std::string & session_id = "");
    std::string read_index() const;
    std::string read_principles_index() const;
    std::vector<BrainNote> list_notes(const std::string & section = "") const;

    // Deterministic zero-token index rebuild (C++ native counterpart of auto-index-brain.sh).
    // Returns true if brain/index.md was updated, false if already in sync (fast exit).
    bool rebuild_index();

    // Pure lexical BM25 + 1-hop [[wikilink]] graph boost + outcome-linked telemetry weighting (no embeddings).
    std::vector<BrainHit> search(const std::string & query, int k = 6, const std::string & section = "") const;

    // Concatenates all notes into one snapshot delimited by "=== slug.md ===" (for meditate / ruminate).
    std::string snapshot(const std::string & section = "") const;

    // Stage 1 deterministic zero-token Auditor (orphaned, broken links, verbose > max_note_lines,
    // high-Jaccard redundant pairs, stale unread/failing notes, missing workspace file references).
    BrainAuditReport audit(const std::string & workspace_dir = "", int min_sessions_for_stale = 5) const;

    // Cross-session historical miner over HOUSHO's own data_dir (*/memory/segments.log + */session.json)
    // and optional ExperienceStore, filtering by frequency & deduplicating against existing brain notes.
    RuminateReport ruminate_scan(const std::string & data_dir, const ExperienceStore * exp = nullptr,
                                 int min_freq = 2) const;

    // Outcome-linked telemetry: update verified/failed counts for notes read during a session.
    bool record_session_outcome(const std::vector<std::string> & read_slugs, const std::string & outcome);

    // Pure parser for structured post-session reflection output (ROUTE / SLUG / CONTENT blocks).
    static std::vector<ReflectionAction> parse_reflection(const std::string & reply);
    // Applies parsed reflection actions to the vault; returns slugs written.
    std::vector<std::string> apply_reflection(const std::vector<ReflectionAction> & actions,
                                              const std::string & source_session = "");

    // Evaluation freeze & integrity digests (index_digest governs KV prefix snapshot reuse).
    std::string freeze();
    bool frozen() const;
    std::string digest() const;
    std::string index_digest() const;
    BrainStats stats() const;

    static std::string render_hits(const std::vector<BrainHit> & hits);
    static std::string render_note(const BrainNote & n, size_t max_chars = 6000);

private:
    std::string path_for(const std::string & slug) const;
    bool resolve_slug_locked(const std::string & raw, std::string * out_slug) const;
    bool read_file_raw(const std::string & path, std::string * out) const;
    bool write_file_atomic(const std::string & path, const std::string & content) const;
    bool rebuild_index_locked();
    void rebuild_principles_index_locked();
    void load_meta_locked();
    void save_meta_locked() const;
    std::vector<BrainNote> scan_notes_locked(const std::string & section = "") const;
    std::string digest_locked() const;

    std::string dir_;
    BrainConfig cfg_;
    mutable std::mutex mu_;
    bool frozen_ = false;
    std::unordered_map<std::string, BrainNoteMeta> meta_;
    uint64_t total_sessions_observed_ = 0;
    uint64_t total_writes_ = 0;
    uint64_t total_deletes_ = 0;
    uint64_t index_rebuilds_ = 0;
};

}  // namespace housho
