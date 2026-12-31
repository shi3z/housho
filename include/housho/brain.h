// Autonomous long-term memory vault (BrainVault): L3 Semantic + L5 Structural Markdown knowledge graph
// integrated with HOUSHO's native runtime, KV prefix sharing, MemoryStore, EpisodicLog, and ExperienceStore.
//
// Design guarantees:
//   - Obsidian-compatible Markdown files with structured YAML frontmatter provenance metadata
//   - Strict 6-state truth lifecycle: hypothesis | observed | verified | disputed | obsolete | archived
//     (AI guesses never saved as verified; duplicate sources never inflate evidence_count)
//   - 4 scopes (session | project | user | shared) + hardware/model isolation so cross-GPU facts never mix
//   - In-memory inverted index cache for <10ms lexical BM25 search even at 10,000+ notes (no vector DB/embeddings)
//   - 2-tier hierarchical index + fixed/dynamic prefix split to preserve KV prefix cache reuse at 100x scale
//   - Deterministic zero-token auto-index, 6-criterion Meditate audit, contradiction detection, archive/restore,
//     Dream 8-field hypothesis creation, 6-way Reflect routing, and freeze() digest for clean evaluation.
#pragma once

#include "housho/episodic.h"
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
    bool telemetry = true;               // track note reads & verified/failed outcome correlation
    bool seed_principles = false;        // idempotently seed the 16 starter engineering principles on open
    int  max_note_lines = 50;            // soft line cap checked by deterministic audit()
    int  audit_early_exit = 3;           // skip LLM review in meditate when actionable audit items < this threshold
    int  hierarchical_threshold = 60;    // above this note count, index.md switches to compact 2-tier summary
};

struct MemorySource {
    std::string session_id;
    uint64_t    event_id = 0;
    std::string kind = "observation";    // observation | user_correction | tool_result | experiment | ai_guess
};

struct BrainNote {
    std::string id;                      // e.g. "mem_00000001"
    std::string slug;                    // e.g. "principles/prove-it-works", "experiments/b60-layout"
    std::string title;                   // extracted from first "# Heading" or derived from slug
    std::string section;                 // principles | knowledge | preferences | projects | experiments |
                                         // failures | decisions | hypotheses | hardware | codebase | rules | plans | backlog | archive
    std::string type;                    // semantic type matching section
    std::string status = "observed";     // hypothesis | observed | verified | disputed | obsolete | archived
    std::string scope = "user";          // session | project | user | shared
    std::string project;
    std::string hardware;
    std::string model;
    std::string content;                 // markdown body (without frontmatter when parsed; full text on disk)
    std::vector<std::string> links;      // normalized [[wikilink]] targets found in content
    std::vector<MemorySource> sources;   // provenance links back to session/event
    std::vector<std::string> supersedes;
    std::vector<std::string> contradicts;
    int64_t created_at_ms = 0;
    int64_t updated_at_ms = 0;
    int64_t last_verified_at_ms = 0;
    int64_t last_used_at_ms = 0;
    int evidence_count = 0;
    int success_count = 0;
    int failure_count = 0;
    bool pinned = false;
    bool disabled = false;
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
    bool pinned = false;
    bool disabled = false;
    std::string original_slug;           // remembered when moved to archive/ for restore
};

struct BrainSearchFilter {
    std::string section;
    std::string project;
    std::string hardware;
    std::string model;
    std::string scope;
    std::string status;
    bool include_archived = false;
    bool include_disabled = false;
    bool include_obsolete = false;
};

struct BrainHit {
    std::string slug;
    std::string title;
    std::string snippet;
    double score = 0;
    uint64_t reads = 0;
    uint64_t verified = 0;
    uint64_t failed = 0;
    std::string status = "observed";
    std::string hardware;
    std::string project;
    std::string scope = "user";
};

struct ValueScore {
    double high_signal = 0;
    double high_frequency = 0;
    double high_impact = 0;
    double novelty = 0;
    double reliability = 0;
    double generality = 0;
    double total = 0;
};

struct BrainAuditItem {
    std::string slug;
    std::string category;                // orphaned | broken_link | verbose | redundant | stale | missing_path | contradiction | unverified_claim
    std::string reason;
    std::string action;                  // index | fix_link | condense | merge | archive | update | resolve_conflict
};

struct BrainAuditReport {
    int total_notes = 0;
    int orphaned = 0, broken_links = 0, verbose = 0, redundant = 0, stale = 0, missing_paths = 0, contradictions = 0;
    bool early_exit = false;
    std::vector<BrainAuditItem> items;
    std::string render() const;
};

struct RuminatePattern {
    std::string kind;                    // error | correction | tool_failure | lesson
    std::string signature;
    std::string sample;
    int count = 0;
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
    std::string route;                   // UPDATE | NEW | BRAIN | PRINCIPLE | SKILL_CANDIDATE | STRUCTURAL | RULE | OPEN_ISSUE | BACKLOG | DISCARD
    std::string slug;
    std::string content;
    std::string hardware;
    std::string project;
    std::string model;
    std::string status;                  // requested status (always capped by truth guardrail for AI writes)
};

struct DreamHypothesis {
    std::string slug;
    std::string hypothesis;
    std::vector<std::string> inspirations;
    std::string rationale;
    std::string falsifiable_condition;
    std::string verification_method;
    std::string compute_resources;
    std::string expected_improvement;
    std::string diff_from_tried;
    std::string project;
    std::string hardware;
    std::string model;
};

struct BrainStats {
    size_t notes = 0, principles = 0, codebase = 0, knowledge = 0, experiments = 0, failures = 0,
           decisions = 0, hypotheses = 0, hardware = 0, preferences = 0, projects = 0,
           rules = 0, plans = 0, backlog = 0, archive = 0, other = 0;
    size_t verified_notes = 0, disputed_notes = 0, pinned_notes = 0, disabled_notes = 0;
    uint64_t total_reads = 0, total_writes = 0, total_deletes = 0, index_rebuilds = 0;
    bool frozen = false;
    std::string digest;
    std::string index_digest;
    std::string stable_prefix_digest;
};

class BrainVault {
public:
    explicit BrainVault(const std::string & dir, BrainConfig cfg = {});

    const std::string & dir() const { return dir_; }
    const BrainConfig & config() const { return cfg_; }

    // Pure helpers (boundary discipline)
    static std::string normalize_slug(const std::string & raw);
    static bool valid_slug(const std::string & slug);
    static std::vector<std::string> extract_wikilinks(const std::string & md);
    static bool valid_status(const std::string & status);
    static bool valid_scope(const std::string & scope);
    static std::string serialize_frontmatter(const BrainNote & n);
    static bool parse_frontmatter(const std::string & raw, BrainNote * out, std::string * body_out);

    // 16 starter principles (idempotent)
    int seed_starter_principles();

    // Backward-compatible CRUD
    bool write_note(const std::string & raw_slug, const std::string & content,
                    const std::string & source_session = "", std::string * err = nullptr);
    // Structured provenance-aware write (enforces truth guardrail: AI guesses cannot write status="verified")
    bool write_note_structured(BrainNote note, bool allow_verified_promotion = false, std::string * err = nullptr);
    bool update_note(const std::string & raw_slug, const std::string & new_content,
                     const MemorySource * add_source = nullptr, const std::string & new_status = "",
                     bool allow_verified = false, std::string * err = nullptr);
    bool delete_note(const std::string & raw_slug, std::string * err = nullptr);
    bool read_note(const std::string & raw_slug, BrainNote * out,
                   bool record_read = true, const std::string & session_id = "");

    // Provenance, lifecycle, conflict, archive, pin, disable/restore
    bool verify_note(const std::string & raw_slug, const MemorySource & proof, std::string * err = nullptr);
    bool link_notes(const std::string & from_slug, const std::string & to_slug,
                    const std::string & relation = "related", std::string * err = nullptr);
    bool archive_note(const std::string & raw_slug, const std::string & reason = "", std::string * err = nullptr);
    bool restore_note(const std::string & archived_slug, std::string * err = nullptr);
    bool set_pinned(const std::string & raw_slug, bool pinned, std::string * err = nullptr);
    bool set_disabled(const std::string & raw_slug, bool disabled, std::string * err = nullptr);
    std::vector<std::pair<std::string, std::string>> list_conflicts() const;
    std::string note_evidence(const std::string & raw_slug) const;
    std::string note_history(const std::string & raw_slug) const;

    // Dream hypothesis creation (8 required fields, strictly locked to status="hypothesis", deduplicated)
    bool write_hypothesis(const DreamHypothesis & h, std::string * err = nullptr);

    // Indexes & Fixed/Dynamic KV Prefix Split
    std::string read_index() const;
    std::string read_principles_index() const;
    std::string read_stable_prefix(size_t max_chars = 2200) const;       // Fixed cacheable prefix (pinned + principles + prefs)
    std::string read_dynamic_index(const std::string & project = "", size_t max_chars = 1800) const; // Compact O(categories) dynamic delta
    std::vector<BrainNote> list_notes(const std::string & section = "", bool include_archived = false) const;
    bool rebuild_index();

    // Fast in-memory lexical BM25 + 1-hop [[wikilink]] + hardware/project affinity + status/telemetry ranking
    std::vector<BrainHit> search(const std::string & query, int k = 6, const std::string & section = "") const;
    std::vector<BrainHit> search_filtered(const std::string & query, int k, const BrainSearchFilter & filter) const;

    // 6-criterion Meditate value evaluation
    ValueScore evaluate_note_value(const std::string & raw_slug) const;

    std::string snapshot(const std::string & section = "") const;
    BrainAuditReport audit(const std::string & workspace_dir = "", int min_sessions_for_stale = 5) const;
    RuminateReport ruminate_scan(const std::string & data_dir, const ExperienceStore * exp = nullptr,
                                 int min_freq = 2, const EpisodicLog * episodic = nullptr) const;
    bool record_session_outcome(const std::vector<std::string> & read_slugs, const std::string & outcome);

    static std::vector<ReflectionAction> parse_reflection(const std::string & reply);
    std::vector<std::string> apply_reflection(const std::vector<ReflectionAction> & actions,
                                              const std::string & source_session = "",
                                              std::vector<ReflectionAction> * skill_candidates_out = nullptr);

    std::string freeze();
    bool frozen() const;
    std::string digest() const;
    std::string index_digest() const;
    std::string stable_prefix_digest() const;
    BrainStats stats() const;

    static std::string render_hits(const std::vector<BrainHit> & hits);
    static std::string render_note(const BrainNote & n, size_t max_chars = 6000);

private:
    struct CachedDoc {
        BrainNote note;
        uint32_t doc_len = 0;
        std::unordered_map<std::string, uint16_t> tf;
    };

    std::string path_for(const std::string & slug) const;
    bool resolve_slug_locked(const std::string & raw, std::string * out_slug) const;
    bool read_file_raw(const std::string & path, std::string * out) const;
    bool write_file_atomic(const std::string & path, const std::string & content) const;
    bool write_note_locked(BrainNote note, bool allow_verified_promotion, std::string * err);
    void rebuild_cache_locked();
    void index_doc_locked(const BrainNote & note);
    void remove_doc_locked(const std::string & slug);
    bool rebuild_index_locked();
    void rebuild_principles_index_locked();
    void load_meta_locked();
    void save_meta_locked() const;
    std::string digest_locked() const;
    std::string next_id_locked();

    std::string dir_;
    BrainConfig cfg_;
    mutable std::mutex mu_;
    bool frozen_ = false;
    std::unordered_map<std::string, BrainNoteMeta> meta_;
    // In-memory index for O(matching_docs) BM25 search even at 10,000+ notes
    std::unordered_map<std::string, CachedDoc> docs_;
    std::unordered_map<std::string, std::vector<std::string>> inv_;      // term -> slugs
    uint64_t total_doc_terms_ = 0;
    uint64_t next_id_seq_ = 1;
    uint64_t total_sessions_observed_ = 0;
    uint64_t total_writes_ = 0;
    uint64_t total_deletes_ = 0;
    uint64_t index_rebuilds_ = 0;
};

}  // namespace housho
