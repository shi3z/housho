// L2 Episodic Memory: append-only persistent event log with byte-offset indexing,
// pre-persistence secret scrubbing, incremental cursor tracking, anti-self-ingestion
// tagging, and all 11 agentic history_* search/navigation primitives.
//
// Design invariants:
//   - Whole semantic units preserved (never forcibly split into fixed 512-token chunks).
//   - Byte-offset index in RAM lets history_read/before/after access any event in O(1)
//     without re-reading huge logs from disk.
//   - Secrets (API keys, Bearer tokens, private keys, passwords) are scrubbed BEFORE
//     any byte reaches disk.
//   - Background-generated events carry origin="background" and are excluded from
//     learning scans by default to prevent infinite self-ingestion loops.
#pragma once

#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace housho {

struct EpisodicEvent {
    uint64_t event_id = 0;               // 1-based monotonic id
    uint64_t file_offset = 0;            // byte offset in episodic.jsonl
    uint32_t file_len = 0;               // line length in bytes
    int64_t  timestamp_ms = 0;           // unix epoch ms
    std::string user_id = "default";     // multi-user isolation boundary
    std::string session_id;
    std::string project;
    std::string kind;                    // user | assistant | tool_call | tool_result | error | correction |
                                         // benchmark | outcome | code_change | decision | experiment
    std::string origin = "user";         // "user" | "background" (background events excluded from learning loops)
    std::string tool;
    std::string model;
    std::string hardware;
    std::string config_summary;
    std::string code_ref;
    std::string outcome;                 // "" | "success" | "failed" | "verified"
    std::string text;                    // full scrubbed event content (never fixed-chunk truncated)
};

struct HistoryHit {
    uint64_t event_id = 0;
    int64_t  timestamp_ms = 0;
    double   score = 0;
    std::string session_id, project, kind, tool, model, hardware, snippet;
};

class EpisodicLog {
public:
    explicit EpisodicLog(const std::string & dir);

    // Scrubs private keys, API tokens (cfm_, sk-, ghp_, AKIA, Bearer, password=...) before persistence.
    static std::string scrub_secrets(const std::string & raw);

    // Append one event atomically; returns assigned event_id (0 on failure).
    uint64_t append(EpisodicEvent ev);

    // O(1) offset-based direct access (reads only the target line from disk).
    bool read(uint64_t event_id, EpisodicEvent * out) const;
    std::vector<EpisodicEvent> before(uint64_t event_id, int count = 5, bool same_session = true) const;
    std::vector<EpisodicEvent> after(uint64_t event_id, int count = 5, bool same_session = true) const;

    // 11 agentic history_* query primitives (all enforce user_id isolation & optional exclude_background)
    std::vector<HistoryHit> search(const std::string & query, int k = 10,
                                   const std::string & user_id = "", bool exclude_background = true) const;
    std::vector<HistoryHit> by_project(const std::string & project, int k = 20, const std::string & user_id = "") const;
    std::vector<HistoryHit> by_session(const std::string & session_id, int k = 50, const std::string & user_id = "") const;
    std::vector<HistoryHit> by_time(int64_t from_ms, int64_t to_ms, int k = 30, const std::string & user_id = "") const;
    std::vector<HistoryHit> by_error(const std::string & query, int k = 20, const std::string & user_id = "") const;
    std::vector<HistoryHit> by_tool(const std::string & tool, int k = 20, const std::string & user_id = "") const;
    std::vector<HistoryHit> by_model(const std::string & model, int k = 20, const std::string & user_id = "") const;
    std::vector<HistoryHit> by_hardware(const std::string & hardware, int k = 20, const std::string & user_id = "") const;

    // Incremental offset cursor for Ruminate (avoids re-scanning entire history unless full_rescan=true)
    uint64_t read_cursor(const std::string & consumer = "ruminate") const;
    bool write_cursor(uint64_t last_event_id, const std::string & consumer = "ruminate") const;
    std::vector<EpisodicEvent> scan_since(uint64_t after_event_id, int max_events = 500,
                                          const std::string & user_id = "", bool exclude_background = true) const;

    size_t size() const;
    uint64_t bytes_on_disk() const;

    static std::string render_hits(const std::vector<HistoryHit> & hits);
    static std::string render_event(const EpisodicEvent & ev, size_t max_chars = 4000);

private:
    struct Meta {
        uint64_t event_id;
        uint64_t offset;
        uint32_t len;
        int64_t  timestamp_ms;
        std::string user_id, session_id, project, kind, origin, tool, model, hardware;
    };

    bool read_at_locked(const Meta & m, EpisodicEvent * out) const;
    void load_index_locked();

    std::string dir_;
    std::string path_;
    mutable std::mutex mu_;
    std::vector<Meta> index_;
    uint64_t file_end_ = 0;
};

}  // namespace housho
