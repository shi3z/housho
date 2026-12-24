#include "housho/memory.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>

namespace housho {

static const char * KIND_NAMES[] = {"user", "assistant", "tool_call", "tool_result", "plan", "decision",
                                    "file_change", "error", "test_result", "agent_message", "note", "mem_view"};

const char * to_string(Kind k) { return KIND_NAMES[(int) k]; }

bool kind_from_string(const std::string & s, Kind * out) {
    for (int i = 0; i < (int) Kind::COUNT; ++i) {
        if (s == KIND_NAMES[i]) { *out = (Kind) i; return true; }
    }
    return false;
}

static double now_s() {
    return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
}

#pragma pack(push, 1)
struct Record {                              // on-disk header, followed by `len` bytes of text
    uint32_t magic;                          // 'HSEG'
    uint8_t  kind;
    int32_t  agent, task;
    uint64_t cause;
    double   time;
    uint32_t len;
};
#pragma pack(pop)
static const uint32_t MAGIC = 0x47455348;

// A very light stemmer, so "stored" finds "store" and "tokens" finds "token". Applied to index and query alike.
static void stem(std::string & w) {
    if (w.size() < 5 || !isalpha((unsigned char) w.back())) return;
    auto ends = [&](const char * suf) {
        const size_t n = strlen(suf);
        return w.size() > n + 2 && w.compare(w.size() - n, n, suf) == 0;
    };
    if (ends("ing")) w.resize(w.size() - 3);
    else if (ends("ed")) w.resize(w.size() - 2);
    else if (ends("es")) w.resize(w.size() - 2);
    else if (ends("s") && !ends("ss")) w.resize(w.size() - 1);
    if (w.size() > 4 && w.back() == 'e') w.pop_back();
}

// Lower-cased alphanumeric runs; identifiers are also split at underscores and case changes, so "parseDate" and
// "parse_date" both match "parse" and "date".
std::vector<std::string> MemoryStore::terms(const std::string & text) {
    std::vector<std::string> out;
    std::string word, part;
    auto flush_part = [&] {
        if (part.size() >= 2 && part != word) out.push_back(part);
        part.clear();
    };
    auto flush_word = [&] {
        if (!word.empty()) {
            std::string lower = word;
            for (char & c : lower) c = (char) tolower((unsigned char) c);
            word = lower;
            flush_part();
            if (word.size() >= 2 || isdigit((unsigned char) word[0])) out.push_back(word);
        }
        word.clear();
        part.clear();
    };
    char prev = 0;
    for (unsigned char ch : text) {
        if (isalnum(ch) || ch == '_' || ch >= 0x80) {
            if (ch == '_') {
                flush_part();
            } else {
                if (isupper(ch) && islower((unsigned char) prev)) flush_part();
                part.push_back((char) tolower(ch));
            }
            word.push_back((char) ch);
        } else {
            flush_word();
        }
        prev = (char) ch;
    }
    flush_word();
    for (std::string & w : out) stem(w);
    return out;
}

// Character n-grams (experimental, HOUSHO_MEMORY_NGRAM; unset leaves the tokenisation above untouched).
//   h2 h3 h23  words and identifiers exactly as terms(), plus n-grams of Japanese/Chinese/Korean runs
//   2 3 23     n-grams of every run between spaces (ASCII punctuation included), no words
static uint32_t next_cp(const std::string & s, size_t & i) {           // invalid bytes come out as a space
    const unsigned char c = (unsigned char) s[i++];
    if (c < 0x80) return c;
    const int n = c >= 0xF0 ? 3 : c >= 0xE0 ? 2 : c >= 0xC0 ? 1 : 0;
    if (n == 0) return ' ';
    uint32_t cp = c & (0x3F >> n);
    for (int k = 0; k < n; ++k) {
        if (i >= s.size() || ((unsigned char) s[i] & 0xC0) != 0x80) return ' ';
        cp = (cp << 6) | ((unsigned char) s[i++] & 0x3F);
    }
    return cp;
}

static void put_cp(std::string & out, uint32_t cp) {
    if (cp < 0x80) out += (char) cp;
    else if (cp < 0x800) { out += (char) (0xC0 | cp >> 6); out += (char) (0x80 | (cp & 0x3F)); }
    else if (cp < 0x10000) { out += (char) (0xE0 | cp >> 12); out += (char) (0x80 | ((cp >> 6) & 0x3F)); out += (char) (0x80 | (cp & 0x3F)); }
    else { out += (char) (0xF0 | cp >> 18); out += (char) (0x80 | ((cp >> 12) & 0x3F)); out += (char) (0x80 | ((cp >> 6) & 0x3F)); out += (char) (0x80 | (cp & 0x3F)); }
}

static bool is_cjk(uint32_t c) {
    return (c >= 0x3041 && c <= 0x30FF && c != 0x30A0 && c != 0x30FB) || (c >= 0x3400 && c <= 0x9FFF) || c == 0x3005 ||
           (c >= 0xAC00 && c <= 0xD7AF) || (c >= 0xF900 && c <= 0xFAFF) || (c >= 0xFF66 && c <= 0xFF9F) ||
           (c >= 0x20000 && c <= 0x3FFFF);
}

static bool is_break(uint32_t c) {          // spaces, controls and non-ASCII punctuation or symbols
    return c <= ' ' || c == 0x7F || (c >= 0x80 && c <= 0xBF) || (c >= 0x2000 && c <= 0x2BFF) ||
           (c >= 0x3000 && c <= 0x3040 && c != 0x3005) || c == 0x30A0 || c == 0x30FB || (c >= 0xFE30 && c <= 0xFE6F) ||
           (c >= 0xFF5F && c <= 0xFF65) || (c >= 0x1F000 && c <= 0x1FAFF);
}

static void grams(const std::vector<uint32_t> & run, size_t n, std::vector<std::string> & out) {
    if (run.empty() || (run.size() == 1 && run[0] < 0x80 && !isalnum((int) run[0]))) return;
    const size_t len = std::min(n, run.size());
    for (size_t i = 0; i + len <= run.size(); ++i) {
        std::string g;
        for (size_t k = 0; k < len; ++k) put_cp(g, run[i + k]);
        out.push_back(std::move(g));
    }
}

std::vector<std::string> MemoryStore::tokens(const std::string & text) const {
    if (ngram_ == 0) return terms(text);
    std::vector<std::string> out;
    std::vector<uint32_t> run;
    std::string words;
    auto flush = [&] {
        if (ngram_ & 2) grams(run, 2, out);
        if ((ngram_ & 3) == 1 || ((ngram_ & 1) && run.size() > 2)) grams(run, 3, out);
        run.clear();
    };
    for (size_t i = 0; i < text.size();) {
        uint32_t c = next_cp(text, i);
        if (c >= 0xFF01 && c <= 0xFF5E) c -= 0xFEE0;                  // full-width forms of ASCII
        if (c < 0x80 && !(ngram_ & 4)) c = (uint32_t) tolower((int) c);
        if (ngram_ & 4) {                                             // hybrid: only CJK runs are cut into grams
            if (is_cjk(c)) { run.push_back(c); words += ' '; }
            else { flush(); if (is_break(c) && c >= 0x80) words += ' '; else put_cp(words, c); }
        } else if (is_break(c)) {
            flush();
        } else {
            run.push_back(c);
        }
    }
    flush();
    if (ngram_ & 4) {
        for (auto & w : terms(words)) out.push_back(std::move(w));
    }
    return out;
}

MemoryStore::MemoryStore(const std::string & dir) {
    if (const char * e = getenv("HOUSHO_MEMORY_NGRAM")) {             // bits: 1 = trigram, 2 = bigram, 4 = hybrid
        const std::string v = e;
        const bool hybrid = !v.empty() && v[0] == 'h';
        const std::string n = hybrid ? v.substr(1) : v;
        ngram_ = n == "2" ? 2 : n == "3" ? 1 : n == "23" ? 3 : 0;
        if (ngram_ && hybrid) ngram_ |= 4;
        if (!ngram_ && !v.empty() && v != "off") throw std::runtime_error("housho: unknown HOUSHO_MEMORY_NGRAM " + v);
    }
    mkdir(dir.c_str(), 0755);
    path_ = dir + "/segments.log";
    fd_ = open(path_.c_str(), O_RDWR | O_CREAT, 0644);
    if (fd_ < 0) throw std::runtime_error("housho: cannot open " + path_);
    struct stat sb;
    fstat(fd_, &sb);
    const uint64_t size = (uint64_t) sb.st_size;
    t0_ = now_s();
    uint64_t off = 0;
    std::string text;
    while (off + sizeof(Record) <= size) {
        Record r;
        if (pread(fd_, &r, sizeof(r), (off_t) off) != (ssize_t) sizeof(r) || r.magic != MAGIC || off + sizeof(r) + r.len > size) {
            break;                           // a torn tail from a crash: everything before it is intact
        }
        text.resize(r.len);
        if (pread(fd_, text.data(), r.len, (off_t) (off + sizeof(r))) != (ssize_t) r.len) break;
        if (meta_.empty()) t0_ = r.time;
        Meta m{off + sizeof(r), r.len, 0, (Kind) r.kind, r.agent, r.task, r.cause, 0, 0, r.time - t0_};
        const Addr addr = meta_.size() + 1;
        auto it = last_.find(r.agent);
        if (it != last_.end()) {
            m.prev = it->second;
            meta_[it->second - 1].next = addr;
        }
        last_[r.agent] = addr;
        if (r.cause) effects_[r.cause].push_back(addr);
        meta_.push_back(m);
        index(addr, text);
        off += sizeof(r) + r.len;
    }
    end_ = off;
    if (end_ != size && ftruncate(fd_, (off_t) end_) != 0) {
        throw std::runtime_error("housho: cannot repair " + path_);
    }
}

MemoryStore::~MemoryStore() {
    if (fd_ >= 0) close(fd_);
}

void MemoryStore::index(Addr addr, const std::string & text) {
    if (meta_[addr - 1].kind == Kind::MemView) return;           // a view of the archive is not part of the archive
    std::unordered_map<std::string, uint32_t> tf;
    uint32_t n = 0;
    for (auto & t : tokens(text)) {
        tf[t]++;
        n++;
    }
    meta_[addr - 1].n_terms = n;
    total_terms_ += n;
    for (auto & kv : tf) {
        inv_[kv.first].push_back({(uint32_t) addr, (uint16_t) std::min<uint32_t>(kv.second, 65535)});
    }
}

Addr MemoryStore::write(Kind kind, int agent, int task, Addr cause, const std::string & text) {
    std::unique_lock<std::shared_mutex> lk(mu_);
    Record r{MAGIC, (uint8_t) kind, agent, task, cause, now_s(), (uint32_t) text.size()};
    std::string buf((const char *) &r, sizeof(r));
    buf += text;
    if (pwrite(fd_, buf.data(), buf.size(), (off_t) end_) != (ssize_t) buf.size()) {
        throw std::runtime_error("housho: write to " + path_ + " failed");
    }
    Meta m{end_ + sizeof(r), r.len, 0, kind, agent, task, cause, 0, 0, r.time - t0_};
    end_ += buf.size();
    const Addr addr = meta_.size() + 1;
    auto it = last_.find(agent);
    if (it != last_.end()) {
        m.prev = it->second;
        meta_[it->second - 1].next = addr;
    }
    last_[agent] = addr;
    if (cause) effects_[cause].push_back(addr);
    meta_.push_back(m);
    index(addr, text);
    return addr;
}

bool MemoryStore::read(Addr addr, Segment * out) const {
    const auto t = std::chrono::steady_clock::now();
    std::shared_lock<std::shared_mutex> lk(mu_);
    if (addr == 0 || addr > meta_.size()) return false;
    const Meta & m = meta_[addr - 1];
    out->addr = addr;
    out->kind = m.kind;
    out->agent = m.agent;
    out->task = m.task;
    out->cause = m.cause;
    out->prev = m.prev;
    out->next = m.next;
    out->time = m.time;
    out->text.resize(m.len);
    const bool ok = pread(fd_, out->text.data(), m.len, (off_t) m.offset) == (ssize_t) m.len;
    st_.reads++;
    st_.read_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
    return ok;
}

std::vector<Hit> MemoryStore::search(const std::string & query, int k, int kind_mask, int agent) const {
    const auto t = std::chrono::steady_clock::now();
    std::vector<Hit> hits;
    std::vector<std::pair<float, uint32_t>> top;
    std::vector<std::string> q = tokens(query);
    std::sort(q.begin(), q.end());
    q.erase(std::unique(q.begin(), q.end()), q.end());
    {
        std::shared_lock<std::shared_mutex> lk(mu_);
        const double N = (double) meta_.size();
        const double avg = N > 0 ? (double) total_terms_ / N : 1.0;
        std::unordered_map<uint32_t, float> score;
        for (const std::string & term : q) {
            auto it = inv_.find(term);
            if (it == inv_.end()) continue;
            const double df = (double) it->second.size();
            const double idf = std::log(1.0 + (N - df + 0.5) / (df + 0.5));
            for (const auto & p : it->second) {
                const Meta & m = meta_[p.first - 1];
                if (kind_mask != -1 && !((kind_mask >> (int) m.kind) & 1)) continue;
                if (agent != -1 && m.agent != agent) continue;
                const double tf = p.second;
                score[p.first] += (float) (idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * m.n_terms / avg)));
            }
        }
        top.reserve(score.size());
        for (auto & kv : score) top.push_back({kv.second, kv.first});
        const size_t kk = std::min<size_t>(top.size(), (size_t) std::max(k, 0));
        std::partial_sort(top.begin(), top.begin() + kk, top.end(), [](const auto & a, const auto & b) {
            return a.first != b.first ? a.first > b.first : a.second > b.second;     // newer first on ties
        });
        top.resize(kk);
        st_.searches++;
    }
    for (auto & p : top) {
        Segment s;
        if (!read(p.second, &s)) continue;
        // snippet: the 240 characters around the first query term found
        size_t at = std::string::npos;
        std::string lower = s.text;
        for (char & c : lower) c = (char) tolower((unsigned char) c);
        for (const std::string & term : q) {
            const size_t f = lower.find(term);
            if (f != std::string::npos && f < at) at = f;
        }
        if (at == std::string::npos) at = 0;
        size_t b = at > 80 ? at - 80 : 0, e = std::min(b + 240, s.text.size());
        auto inside = [&](size_t i) { return i < s.text.size() && ((unsigned char) s.text[i] & 0xC0) == 0x80; };
        while (inside(b)) ++b;                        // never cut a UTF-8 character in half
        while (e > b && inside(e)) --e;
        std::string snip = s.text.substr(b, e - b);
        for (char & c : snip) if (c == '\n') c = ' ';
        hits.push_back({p.second, s.kind, s.agent, p.first, (b ? "..." : "") + snip + (e < s.text.size() ? "..." : "")});
    }
    {
        std::unique_lock<std::shared_mutex> lk(mu_);
        st_.search_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
    }
    return hits;
}

Addr MemoryStore::prev(Addr addr) const {
    std::shared_lock<std::shared_mutex> lk(mu_);
    return addr && addr <= meta_.size() ? meta_[addr - 1].prev : 0;
}

Addr MemoryStore::next(Addr addr) const {
    std::shared_lock<std::shared_mutex> lk(mu_);
    return addr && addr <= meta_.size() ? meta_[addr - 1].next : 0;
}

std::vector<Addr> MemoryStore::trace(Addr addr) const {
    std::shared_lock<std::shared_mutex> lk(mu_);
    std::vector<Addr> out;
    while (addr && addr <= meta_.size() && out.size() < 64) {
        addr = meta_[addr - 1].cause;
        if (addr) out.push_back(addr);
    }
    return out;
}

std::vector<Addr> MemoryStore::effects(Addr addr) const {
    std::shared_lock<std::shared_mutex> lk(mu_);
    auto it = effects_.find(addr);
    return it == effects_.end() ? std::vector<Addr>() : it->second;
}

Addr MemoryStore::last_of(int agent) const {
    std::shared_lock<std::shared_mutex> lk(mu_);
    auto it = last_.find(agent);
    return it == last_.end() ? 0 : it->second;
}

MemoryStats MemoryStore::stats() const {
    std::shared_lock<std::shared_mutex> lk(mu_);
    MemoryStats s = st_;
    s.segments = meta_.size();
    s.bytes_on_disk = end_;
    s.index_terms = inv_.size();
    for (const auto & kv : inv_) s.index_postings += kv.second.size();
    return s;
}

}  // namespace housho
