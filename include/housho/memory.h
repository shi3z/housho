// Persistent virtual context memory.
//
// Everything an agent sees or produces is appended to a log on disk as a segment with a stable virtual address.
// RAM holds only the index (offsets, links, an inverted index for search); segment text is read from disk on
// demand, so the history an agent can navigate is bounded by disk, not by RAM or VRAM.
//
// Search is lexical (BM25) and meant to be called repeatedly by the agent: a hit carries the address, and
// read / prev / next / trace let the agent walk outwards from it. Nothing is ever rewritten: provenance (who wrote
// it, when, in reply to what) is part of every segment.
#pragma once

#include <cstdint>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace housho {

using Addr = uint64_t;                       // stable virtual address of a segment; 0 means "none"

enum class Kind : uint8_t {
    User, Assistant, ToolCall, ToolResult, Plan, Decision, FileChange, Error, TestResult, AgentMessage, Note,
    MemView,                             // what a memory tool showed an agent: kept for its own digest, never searched
    COUNT
};
const char * to_string(Kind k);
bool kind_from_string(const std::string & s, Kind * out);

struct Segment {
    Addr addr = 0;
    Kind kind = Kind::Note;
    int32_t agent = 0;                       // who wrote it
    int32_t task = 0;                        // task or stage it belongs to
    Addr cause = 0;                          // what it answers (a tool result's call, a reply's message, ...)
    Addr prev = 0, next = 0;                 // neighbours in the same agent's timeline
    double time = 0;                         // seconds since the store was created
    std::string text;
};

struct Hit {
    Addr addr;
    Kind kind;
    int32_t agent;
    float score;
    std::string snippet;                     // the passage around the best matching terms
};

struct MemoryStats {
    uint64_t segments = 0, bytes_on_disk = 0, index_terms = 0, index_postings = 0;
    uint64_t searches = 0, reads = 0;
    double search_s = 0, read_s = 0;         // accumulated time inside search() and read()
};

class MemoryStore {
public:
    // Opens (or creates) <dir>/segments.log and rebuilds the index from it.
    explicit MemoryStore(const std::string & dir);
    ~MemoryStore();

    Addr write(Kind kind, int agent, int task, Addr cause, const std::string & text);
    bool read(Addr addr, Segment * out) const;

    // kind_mask: bit i set = Kind i allowed (-1: all). agent: -1 for any.
    std::vector<Hit> search(const std::string & query, int k = 8, int kind_mask = -1, int agent = -1) const;

    Addr prev(Addr addr) const;
    Addr next(Addr addr) const;
    std::vector<Addr> trace(Addr addr) const;        // cause chain, nearest first
    std::vector<Addr> effects(Addr addr) const;      // segments whose cause is addr
    Addr last_of(int agent) const;

    MemoryStats stats() const;

    static std::vector<std::string> terms(const std::string & text);   // the tokenisation search uses

private:
    struct Meta {
        uint64_t offset;                     // of the text in the log
        uint32_t len;
        uint32_t n_terms;
        Kind kind;
        int32_t agent, task;
        Addr cause, prev, next;
        double time;
    };
    void index(Addr addr, const std::string & text);
    std::vector<std::string> tokens(const std::string & text) const;   // terms(), or n-grams when enabled

    int ngram_ = 0;                          // HOUSHO_MEMORY_NGRAM, read when the store is opened

    std::string path_;
    int fd_ = -1;
    uint64_t end_ = 0;
    double t0_ = 0;
    mutable std::shared_mutex mu_;
    std::vector<Meta> meta_;                 // meta_[addr - 1]
    std::unordered_map<std::string, std::vector<std::pair<uint32_t, uint16_t>>> inv_;   // term -> (addr, tf)
    std::unordered_map<int32_t, Addr> last_;                                           // agent -> newest segment
    std::unordered_map<Addr, std::vector<Addr>> effects_;
    uint64_t total_terms_ = 0;
    mutable MemoryStats st_;
};

}  // namespace housho
