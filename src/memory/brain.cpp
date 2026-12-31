#include "housho/brain.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <unordered_set>

#include <nlohmann/json.hpp>

namespace housho {

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {

int64_t now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

uint64_t fnv64(const std::string & s, uint64_t h) {
    for (unsigned char c : s) h = (h ^ c) * 1099511628211ull;
    return h;
}

std::string trim_str(const std::string & s) {
    size_t a = 0, b = s.size();
    while (a < b && std::isspace((unsigned char) s[a])) a++;
    while (b > a && std::isspace((unsigned char) s[b - 1])) b--;
    return s.substr(a, b - a);
}

int count_lines(const std::string & s) {
    if (s.empty()) return 0;
    int n = 1;
    for (char c : s) if (c == '\n') n++;
    if (s.back() == '\n') n--;
    return n;
}

std::string extract_title(const std::string & md, const std::string & fallback_slug) {
    std::istringstream in(md);
    std::string line;
    while (std::getline(in, line)) {
        std::string t = trim_str(line);
        if (t.rfind("# ", 0) == 0 && t.size() > 2) return trim_str(t.substr(2));
    }
    return fallback_slug;
}

std::string section_of(const std::string & slug) {
    const size_t p = slug.find('/');
    return p == std::string::npos ? std::string() : slug.substr(0, p);
}

std::string capitalize(const std::string & s) {
    if (s.empty()) return s;
    std::string out = s;
    out[0] = (char) std::toupper((unsigned char) out[0]);
    return out;
}

// Normalize a noisy error or correction string into a stable grouping signature (strips numbers/hex/paths).
std::string normalize_signature(const std::string & raw) {
    std::string s = raw;
    const size_t nl = s.find('\n');
    if (nl != std::string::npos) s.resize(nl);
    s = trim_str(s);
    if (s.size() > 140) s.resize(140);
    std::string out;
    bool in_num = false;
    for (size_t i = 0; i < s.size(); ++i) {
        unsigned char c = (unsigned char) s[i];
        if (c == '0' && i + 1 < s.size() && (s[i + 1] == 'x' || s[i + 1] == 'X')) {
            out += "<HEX>";
            i += 2;
            while (i < s.size() && std::isxdigit((unsigned char) s[i])) i++;
            i--;
            in_num = false;
            continue;
        }
        if (std::isdigit(c)) {
            if (!in_num) { out += "#"; in_num = true; }
            continue;
        }
        in_num = false;
        out += (char) std::tolower(c);
    }
    return trim_str(out);
}

bool looks_like_correction(const std::string & text) {
    std::string low = text;
    for (char & c : low) if ((unsigned char) c < 0x80) c = (char) std::tolower((unsigned char) c);
    static const char * kCues[] = {
        "instead of", "don't ", "do not ", "stop doing", "wrong ", "actually,", "no, ",
        "never ", "always use", "you forgot", "fix that", "not what i",
        "ではなく", "間違い", "ちがう", "違う", "やめて", "使わないで", "しないで", "直して", "修正して"
    };
    for (const char * cue : kCues) {
        if (low.find(cue) != std::string::npos) return true;
    }
    return false;
}

struct StarterPrinciple {
    const char * slug;
    const char * group;
    const char * body;
};

// 16 foundational engineering principles adapted concisely from poteto/brainmaxxing (<50 lines each).
static const StarterPrinciple kStarterPrinciples[] = {
    {"principles/foundational-thinking", "Core",
     "# Foundational Thinking\n\n"
     "- Optimize structural decisions (data models, boundaries) for option value; optimize code-level decisions for simplicity.\n"
     "- Define core data structures and trace dominant access patterns before writing logic.\n"
     "- Scaffold infrastructure and verification harnesses before features; keep commits small and single-purpose.\n"
     "- Concurrency check: before sharing mutable state, ask what breaks under concurrent writes; isolate if unsafe.\n"},
    {"principles/redesign-from-first-principles", "Core",
     "# Redesign From First Principles\n\n"
     "- Do not bolt requirements onto mismatched abstractions; ask what design emerges if known from day one.\n"
     "- Read all affected files holistically before editing, then deliver the unified design incrementally.\n"
     "- Propagate structural changes consistently through types, docs, and tests.\n"},
    {"principles/subtract-before-you-add", "Core",
     "# Subtract Before You Add\n\n"
     "- Remove dead weight and redundant complexity before building new capabilities.\n"
     "- Design for observed usage rather than speculative edge cases.\n"
     "- Delete low-value notes, stubs, and redundant prompt instructions instead of accumulating them.\n"},
    {"principles/outcome-oriented-execution", "Core",
     "# Outcome-Oriented Execution\n\n"
     "- Optimize for a clean, verifiable end state rather than preserving awkward transitional shims.\n"
     "- Final end-to-end verification is non-negotiable; intermediate states may be scoped and reversible.\n"},
    {"principles/experience-first", "Core",
     "# Experience First\n\n"
     "- Every option, flag, and mechanism must earn its place in the core workflow.\n"
     "- Prefer a lean, reliable set of capabilities over bloated, fragile features.\n"
     "- Keep defaults safe and zero-overhead for normal usage.\n"},
    {"principles/exhaust-the-design-space", "Core",
     "# Exhaust the Design Space\n\n"
     "- For novel architectural choices with multiple viable approaches, compare 2-3 concrete options before committing.\n"
     "- Skip exploration when constraints or existing conventions dictate one clear path.\n"},
    {"principles/boundary-discipline", "Architecture",
     "# Boundary Discipline\n\n"
     "- Place validation, sanitization, and error handling at system boundaries (CLI, HTTP, disk, config).\n"
     "- Keep core business logic in pure, framework-free functions that operate on validated typed state.\n"
     "- Avoid scattered redundant checks deep inside internal call chains.\n"},
    {"principles/make-operations-idempotent", "Architecture",
     "# Make Operations Idempotent\n\n"
     "- Every state-mutating operation must converge to the same clean state if run twice or after a mid-run crash.\n"
     "- Use atomic writes (temp file + fsync + rename) and content-equivalence checks.\n"
     "- Scan and reconcile existing state on startup instead of assuming a clean slate.\n"},
    {"principles/migrate-callers-then-delete-legacy-apis", "Architecture",
     "# Migrate Callers Then Delete Legacy APIs\n\n"
     "- When replacing an internal API, migrate callers and remove the superseded path in the same wave when safe.\n"
     "- Avoid permanent dual-path drift unless external backward compatibility is explicitly required.\n"},
    {"principles/serialize-shared-state-mutations", "Architecture",
     "# Serialize Shared-State Mutations\n\n"
     "- Enforce serialization structurally (mutexes, lockfiles, atomic renames, isolated worktrees) rather than by convention.\n"
     "- When concurrent actors touch shared mutable state, either serialize writes or eliminate sharing via isolation.\n"},
    {"principles/prove-it-works", "Verification",
     "# Prove It Works\n\n"
     "- \"It compiles\" is never sufficient verification; execute the real code path end-to-end.\n"
     "- Inspect actual outputs, diffs, and runtime behavior directly instead of relying on proxies or self-reports.\n"
     "- Every new behavior requires automated tests asserting outcomes and failure modes.\n"},
    {"principles/fix-root-causes", "Verification",
     "# Fix Root Causes\n\n"
     "- Reproduce the failure first, trace to bedrock, and fix the underlying cause rather than papering over symptoms.\n"
     "- Grep for the same buggy pattern across the codebase and fix all instances.\n"
     "- On restart bugs, suspect stale persistent state (caches, metadata, locks) before blaming code.\n"},
    {"principles/cost-aware-delegation", "Delegation",
     "# Cost-Aware Delegation\n\n"
     "- Account for token, turn, and GPU budgets before running extra LLM passes; use deterministic gates first.\n"
     "- Front-load compact summaries/indexes so agents avoid repeated rediscovery turns.\n"
     "- Cap phase scope to keep verification tight and reversible.\n"},
    {"principles/guard-the-context-window", "Delegation",
     "# Guard the Context Window\n\n"
     "- Context tokens are finite and non-renewable inside a session; every injected token must earn its place.\n"
     "- Inject link-only indexes, not full note bodies; read full notes selectively on demand.\n"
     "- Keep stable shared prefixes cacheable across sessions via parked KV snapshots.\n"},
    {"principles/never-block-on-the-human", "Delegation",
     "# Never Block on the Human\n\n"
     "- Proceed autonomously on reversible, safe engineering actions (code, tests, notes) and present verifiable results.\n"
     "- Always pause for approval before irreversible or destructive actions (production restarts, deletions, external sends).\n"},
    {"principles/encode-lessons-in-structure", "Meta",
     "# Encode Lessons in Structure\n\n"
     "- Whenever the same mistake or instruction recurs, encode it as a structural mechanism (test, lint, runtime guard, hook) rather than prose.\n"
     "- Route each learning to the right layer: one-off/durable knowledge -> brain/, recurring invariant -> rules/ or code check, systemic pattern -> principles/.\n"
     "- Close the loop: capture, route, and verify rather than merely acknowledging.\n"},
};

}  // namespace

// ---- static helpers ---------------------------------------------------------------------------------------------

std::string BrainVault::normalize_slug(const std::string & raw) {
    std::string s = trim_str(raw);
    if (s.size() >= 4 && s.rfind("[[", 0) == 0 && s.compare(s.size() - 2, 2, "]]") == 0) {
        s = trim_str(s.substr(2, s.size() - 4));
    }
    const size_t hash = s.find('#');
    if (hash != std::string::npos) s.resize(hash);
    const size_t pipe = s.find('|');
    if (pipe != std::string::npos) s.resize(pipe);
    s = trim_str(s);
    if (s.rfind("brain/", 0) == 0) s = s.substr(6);
    if (s.size() > 3 && s.compare(s.size() - 3, 3, ".md") == 0) s.resize(s.size() - 3);
    std::string out;
    bool prev_slash = false, prev_dash = false;
    for (unsigned char c : s) {
        if (c == '\\') c = '/';
        if (c == '/') {
            if (!out.empty() && !prev_slash) out += '/';
            prev_slash = true;
            prev_dash = false;
        } else if (std::isalnum(c)) {
            out += (char) std::tolower(c);
            prev_slash = false;
            prev_dash = false;
        } else if (c == '-' || c == '_' || std::isspace(c)) {
            if (!out.empty() && !prev_slash && !prev_dash) {
                out += '-';
                prev_dash = true;
            }
        }
    }
    while (!out.empty() && (out.back() == '/' || out.back() == '-')) out.pop_back();
    return out;
}

bool BrainVault::valid_slug(const std::string & slug) {
    if (slug.empty() || slug.size() > 160) return false;
    if (slug == "index" || slug.front() == '/' || slug.back() == '/') return false;
    if (slug.find("..") != std::string::npos || slug.find("//") != std::string::npos) return false;
    for (unsigned char c : slug) {
        if (!(std::islower(c) || std::isdigit(c) || c == '-' || c == '/')) return false;
    }
    return true;
}

std::vector<std::string> BrainVault::extract_wikilinks(const std::string & md) {
    std::vector<std::string> out;
    std::set<std::string> seen;
    size_t pos = 0;
    while ((pos = md.find("[[", pos)) != std::string::npos) {
        const size_t end = md.find("]]", pos + 2);
        if (end == std::string::npos) break;
        const std::string raw = md.substr(pos + 2, end - pos - 2);
        pos = end + 2;
        const std::string norm = normalize_slug(raw);
        if (!norm.empty() && seen.insert(norm).second) out.push_back(norm);
    }
    return out;
}

// ---- BrainVault core --------------------------------------------------------------------------------------------

BrainVault::BrainVault(const std::string & dir, BrainConfig cfg) : dir_(dir), cfg_(cfg) {
    fs::create_directories(dir_);
    frozen_ = fs::exists(dir_ + "/FROZEN");
    load_meta_locked();
    if (cfg_.seed_principles && !frozen_) {
        seed_starter_principles();
    } else if (cfg_.auto_index && !frozen_ && !fs::exists(dir_ + "/index.md")) {
        rebuild_index_locked();
    }
}

std::string BrainVault::path_for(const std::string & slug) const {
    return dir_ + "/" + slug + ".md";
}

bool BrainVault::read_file_raw(const std::string & path, std::string * out) const {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    std::ostringstream ss;
    ss << in.rdbuf();
    *out = ss.str();
    return true;
}

bool BrainVault::write_file_atomic(const std::string & path, const std::string & content) const {
    const fs::path p(path);
    std::error_code ec;
    fs::create_directories(p.parent_path(), ec);
    const std::string tmp = path + ".tmp." + std::to_string((long long) ::getpid());
    const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return false;
    size_t off = 0;
    while (off < content.size()) {
        const ssize_t n = ::write(fd, content.data() + off, content.size() - off);
        if (n <= 0) { ::close(fd); ::unlink(tmp.c_str()); return false; }
        off += (size_t) n;
    }
    ::fsync(fd);
    ::close(fd);
    if (::rename(tmp.c_str(), path.c_str()) != 0) {
        ::unlink(tmp.c_str());
        return false;
    }
    return true;
}

void BrainVault::load_meta_locked() {
    meta_.clear();
    std::string raw;
    if (!read_file_raw(dir_ + "/.brain_meta.json", &raw)) return;
    try {
        json j = json::parse(raw);
        total_sessions_observed_ = j.value("total_sessions_observed", (uint64_t) 0);
        if (j.contains("notes") && j["notes"].is_object()) {
            for (auto it = j["notes"].begin(); it != j["notes"].end(); ++it) {
                const json & v = it.value();
                BrainNoteMeta m;
                m.reads = v.value("reads", (uint64_t) 0);
                m.sessions_used = v.value("sessions_used", (uint64_t) 0);
                m.verified_outcomes = v.value("verified_outcomes", (uint64_t) 0);
                m.failed_outcomes = v.value("failed_outcomes", (uint64_t) 0);
                m.last_read_ms = v.value("last_read_ms", (int64_t) 0);
                m.updated_ms = v.value("updated_ms", (int64_t) 0);
                m.source_session = v.value("source_session", std::string());
                meta_[it.key()] = std::move(m);
            }
        }
    } catch (...) {
        // Resilient to corrupt metadata; markdown notes remain intact on disk.
    }
}

void BrainVault::save_meta_locked() const {
    if (!cfg_.telemetry) return;
    json notes = json::object();
    for (const auto & kv : meta_) {
        const auto & m = kv.second;
        notes[kv.first] = {
            {"reads", m.reads},
            {"sessions_used", m.sessions_used},
            {"verified_outcomes", m.verified_outcomes},
            {"failed_outcomes", m.failed_outcomes},
            {"last_read_ms", m.last_read_ms},
            {"updated_ms", m.updated_ms},
            {"source_session", m.source_session}
        };
    }
    json j = {{"schema", "housho-brain-meta-1"}, {"total_sessions_observed", total_sessions_observed_}, {"notes", notes}};
    write_file_atomic(dir_ + "/.brain_meta.json", j.dump(1) + "\n");
}

std::vector<BrainNote> BrainVault::scan_notes_locked(const std::string & section) const {
    std::vector<BrainNote> out;
    std::error_code ec;
    if (!fs::exists(dir_, ec)) return out;
    const fs::path root(dir_);
    for (const auto & ent : fs::recursive_directory_iterator(root, ec)) {
        if (!ent.is_regular_file(ec)) continue;
        const fs::path p = ent.path();
        if (p.extension() != ".md") continue;
        const std::string fname = p.filename().string();
        if (!fname.empty() && fname[0] == '.') continue;
        const fs::path rel = fs::relative(p, root, ec);
        std::string slug = rel.generic_string();
        if (slug.size() > 3 && slug.compare(slug.size() - 3, 3, ".md") == 0) slug.resize(slug.size() - 3);
        if (slug == "index") continue;
        const std::string sec = section_of(slug);
        if (!section.empty() && sec != section) continue;
        std::string content;
        if (!read_file_raw(p.string(), &content)) continue;
        BrainNote n;
        n.slug = slug;
        n.section = sec;
        n.title = extract_title(content, slug);
        n.content = std::move(content);
        n.links = extract_wikilinks(n.content);
        n.lines = count_lines(n.content);
        struct stat sb;
        if (::stat(p.string().c_str(), &sb) == 0) n.mtime_ms = (int64_t) sb.st_mtime * 1000LL;
        out.push_back(std::move(n));
    }
    std::sort(out.begin(), out.end(), [](const BrainNote & a, const BrainNote & b) { return a.slug < b.slug; });
    return out;
}

bool BrainVault::resolve_slug_locked(const std::string & raw, std::string * out_slug) const {
    const std::string norm = normalize_slug(raw);
    if (norm == "index") { *out_slug = "index"; return fs::exists(dir_ + "/index.md"); }
    if (valid_slug(norm) && fs::exists(path_for(norm))) {
        *out_slug = norm;
        return true;
    }
    // Fallback: match by basename if unambiguous (Obsidian wikilink resolution order)
    if (norm.find('/') == std::string::npos && !norm.empty()) {
        std::vector<std::string> matches;
        for (const auto & n : scan_notes_locked()) {
            const size_t p = n.slug.rfind('/');
            const std::string base = p == std::string::npos ? n.slug : n.slug.substr(p + 1);
            if (base == norm) matches.push_back(n.slug);
        }
        if (matches.size() == 1) {
            *out_slug = matches[0];
            return true;
        }
    }
    return false;
}

void BrainVault::rebuild_principles_index_locked() {
    const auto pnotes = scan_notes_locked("principles");
    if (pnotes.empty()) return;
    std::map<std::string, std::string> starter_group;
    for (const auto & sp : kStarterPrinciples) starter_group[sp.slug] = sp.group;

    std::vector<std::string> group_order = {"Core", "Architecture", "Verification", "Delegation", "Meta", "Learned"};
    std::map<std::string, std::vector<std::string>> grouped;
    for (const auto & n : pnotes) {
        auto it = starter_group.find(n.slug);
        const std::string g = it != starter_group.end() ? it->second : std::string("Learned");
        grouped[g].push_back(n.slug);
    }
    std::ostringstream out;
    out << "# Principles\n";
    for (const auto & g : group_order) {
        auto it = grouped.find(g);
        if (it == grouped.end() || it->second.empty()) continue;
        out << "\n## " << g << "\n";
        for (const auto & slug : it->second) out << "- [[" << slug << "]]\n";
    }
    const std::string next = out.str();
    std::string cur;
    if (read_file_raw(dir_ + "/principles.md", &cur) && cur == next) return;
    write_file_atomic(dir_ + "/principles.md", next);
}

bool BrainVault::rebuild_index_locked() {
    const auto notes = scan_notes_locked();
    std::vector<std::string> disk_slugs;
    disk_slugs.reserve(notes.size());
    for (const auto & n : notes) disk_slugs.push_back(n.slug);
    std::sort(disk_slugs.begin(), disk_slugs.end());

    // Fast-exit check (exact behavior of auto-index-brain.sh)
    std::string cur;
    if (read_file_raw(dir_ + "/index.md", &cur)) {
        std::vector<std::string> indexed = extract_wikilinks(cur);
        std::sort(indexed.begin(), indexed.end());
        if (indexed == disk_slugs) return false;
    }

    // Group by top-level directory; also include root note matching a directory name (e.g. principles -> ## Principles)
    std::set<std::string> dirs;
    for (const auto & s : disk_slugs) {
        const std::string sec = section_of(s);
        if (!sec.empty()) dirs.insert(sec);
    }
    std::ostringstream out;
    out << "# Brain\n";
    std::set<std::string> emitted;
    for (const auto & d : dirs) {
        out << "\n## " << capitalize(d) << "\n";
        for (const auto & s : disk_slugs) {
            if (s == d || s.rfind(d + "/", 0) == 0) {
                out << "- [[" << s << "]]\n";
                emitted.insert(s);
            }
        }
    }
    std::vector<std::string> standalone;
    for (const auto & s : disk_slugs) {
        if (!emitted.count(s)) standalone.push_back(s);
    }
    if (!standalone.empty()) {
        out << "\n## Other\n";
        for (const auto & s : standalone) out << "- [[" << s << "]]\n";
    }
    out << "\n";
    if (write_file_atomic(dir_ + "/index.md", out.str())) {
        index_rebuilds_++;
        return true;
    }
    return false;
}

int BrainVault::seed_starter_principles() {
    std::lock_guard<std::mutex> lk(mu_);
    if (frozen_) return 0;
    int created = 0;
    for (const auto & sp : kStarterPrinciples) {
        const std::string p = path_for(sp.slug);
        if (!fs::exists(p)) {
            if (write_file_atomic(p, sp.body)) {
                created++;
                meta_[sp.slug].updated_ms = now_ms();
            }
        }
    }
    if (!fs::exists(dir_ + "/plans/index.md")) {
        write_file_atomic(dir_ + "/plans/index.md", "# Plans\n");
    }
    rebuild_principles_index_locked();
    if (cfg_.auto_index) rebuild_index_locked();
    save_meta_locked();
    return created;
}

bool BrainVault::write_note(const std::string & raw_slug, const std::string & content,
                            const std::string & source_session, std::string * err) {
    std::lock_guard<std::mutex> lk(mu_);
    if (frozen_) {
        if (err) *err = "brain vault is frozen";
        return false;
    }
    if (raw_slug.find("..") != std::string::npos || (!raw_slug.empty() && raw_slug.front() == '/')) {
        if (err) *err = "invalid brain slug (path traversal/absolute path): " + raw_slug;
        return false;
    }
    const std::string slug = normalize_slug(raw_slug);
    if (!valid_slug(slug)) {
        if (err) *err = "invalid brain slug: " + raw_slug;
        return false;
    }
    std::string body = content;
    if (!body.empty() && body.back() != '\n') body += '\n';
    if (!write_file_atomic(path_for(slug), body)) {
        if (err) *err = "failed to write note: " + slug;
        return false;
    }
    total_writes_++;
    auto & m = meta_[slug];
    m.updated_ms = now_ms();
    if (!source_session.empty()) m.source_session = source_session;
    if (section_of(slug) == "principles") rebuild_principles_index_locked();
    if (cfg_.auto_index) rebuild_index_locked();
    save_meta_locked();
    return true;
}

bool BrainVault::delete_note(const std::string & raw_slug, std::string * err) {
    std::lock_guard<std::mutex> lk(mu_);
    if (frozen_) {
        if (err) *err = "brain vault is frozen";
        return false;
    }
    std::string slug;
    if (!resolve_slug_locked(raw_slug, &slug) || slug == "index") {
        if (err) *err = "no such brain note: " + raw_slug;
        return false;
    }
    std::error_code ec;
    if (!fs::remove(path_for(slug), ec)) {
        if (err) *err = "failed to remove note: " + slug;
        return false;
    }
    total_deletes_++;
    meta_.erase(slug);
    if (section_of(slug) == "principles") rebuild_principles_index_locked();
    if (cfg_.auto_index) rebuild_index_locked();
    save_meta_locked();
    return true;
}

bool BrainVault::read_note(const std::string & raw_slug, BrainNote * out,
                           bool record_read, const std::string & session_id) {
    std::lock_guard<std::mutex> lk(mu_);
    std::string slug;
    if (!resolve_slug_locked(raw_slug, &slug)) return false;
    std::string content;
    const std::string p = slug == "index" ? (dir_ + "/index.md") : path_for(slug);
    if (!read_file_raw(p, &content)) return false;
    if (out) {
        out->slug = slug;
        out->section = section_of(slug);
        out->title = extract_title(content, slug);
        out->links = extract_wikilinks(content);
        out->lines = count_lines(content);
        out->content = std::move(content);
        struct stat sb;
        out->mtime_ms = (::stat(p.c_str(), &sb) == 0) ? (int64_t) sb.st_mtime * 1000LL : 0;
    }
    if (record_read && cfg_.telemetry && !frozen_ && slug != "index") {
        auto & m = meta_[slug];
        m.reads++;
        m.last_read_ms = now_ms();
        if (!session_id.empty() && m.source_session != session_id) {
            m.sessions_used++;
        }
        save_meta_locked();
    }
    return true;
}

std::string BrainVault::read_index() const {
    std::lock_guard<std::mutex> lk(mu_);
    std::string s;
    read_file_raw(dir_ + "/index.md", &s);
    return s;
}

std::string BrainVault::read_principles_index() const {
    std::lock_guard<std::mutex> lk(mu_);
    std::string s;
    read_file_raw(dir_ + "/principles.md", &s);
    return s;
}

std::vector<BrainNote> BrainVault::list_notes(const std::string & section) const {
    std::lock_guard<std::mutex> lk(mu_);
    return scan_notes_locked(section);
}

bool BrainVault::rebuild_index() {
    std::lock_guard<std::mutex> lk(mu_);
    if (frozen_) return false;
    return rebuild_index_locked();
}

// ---- Pure Lexical BM25 + 1-hop [[wikilink]] boost + Outcome Telemetry Weighting --------------------------------

std::vector<BrainHit> BrainVault::search(const std::string & query, int k, const std::string & section) const {
    std::lock_guard<std::mutex> lk(mu_);
    const auto notes = scan_notes_locked(section);
    if (notes.empty() || k <= 0) return {};

    std::vector<std::string> qterms = MemoryStore::terms(query);
    std::sort(qterms.begin(), qterms.end());
    qterms.erase(std::unique(qterms.begin(), qterms.end()), qterms.end());
    if (qterms.empty()) return {};

    const double N = (double) notes.size();
    std::vector<std::unordered_map<std::string, uint32_t>> tfs(notes.size());
    std::vector<uint32_t> doc_len(notes.size(), 0);
    std::unordered_map<std::string, uint32_t> df;
    std::unordered_map<std::string, size_t> slug_idx;
    double total_len = 0;

    for (size_t i = 0; i < notes.size(); ++i) {
        slug_idx[notes[i].slug] = i;
        // Weight slug & title slightly higher by including them twice
        const std::string corpus = notes[i].slug + " " + notes[i].title + " " + notes[i].title + "\n" + notes[i].content;
        const auto ts = MemoryStore::terms(corpus);
        doc_len[i] = (uint32_t) ts.size();
        total_len += (double) ts.size();
        for (const auto & t : ts) tfs[i][t]++;
        for (const auto & kv : tfs[i]) df[kv.first]++;
    }
    const double avg_len = std::max(1.0, total_len / N);

    // 1) Base BM25 score
    std::vector<double> scores(notes.size(), 0.0);
    for (size_t i = 0; i < notes.size(); ++i) {
        // Skip pure link-only index files like plans/index unless explicitly queried
        if (notes[i].slug == "principles" || notes[i].slug == "plans/index") continue;
        double s = 0.0;
        for (const auto & qt : qterms) {
            auto it = tfs[i].find(qt);
            if (it == tfs[i].end()) continue;
            const double d = (double) df[qt];
            const double idf = std::log(1.0 + (N - d + 0.5) / (d + 0.5));
            const double tf = (double) it->second;
            s += idf * (tf * 2.2) / (tf + 1.2 * (0.25 + 0.75 * (double) doc_len[i] / avg_len));
        }
        scores[i] = s;
    }

    // 2) 1-hop [[wikilink]] neighbor boost (pure graph propagation, zero embeddings)
    std::vector<double> boosted = scores;
    for (size_t i = 0; i < notes.size(); ++i) {
        if (scores[i] <= 0.0) continue;
        for (const auto & lnk : notes[i].links) {
            auto it = slug_idx.find(lnk);
            if (it != slug_idx.end() && it->second != i) {
                boosted[it->second] += 0.15 * scores[i];
            }
        }
    }

    // 3) Outcome-linked telemetry weighting (high-signal verified notes rank higher)
    std::vector<BrainHit> hits;
    for (size_t i = 0; i < notes.size(); ++i) {
        if (boosted[i] <= 0.0) continue;
        double sc = boosted[i];
        uint64_t reads = 0, ver = 0, fail = 0;
        auto mit = meta_.find(notes[i].slug);
        if (mit != meta_.end()) {
            reads = mit->second.reads;
            ver = mit->second.verified_outcomes;
            fail = mit->second.failed_outcomes;
            if (cfg_.telemetry) {
                double mult = 1.0 + 0.12 * std::log1p((double) ver) - 0.08 * std::log1p((double) fail);
                mult = std::max(0.75, std::min(1.60, mult));
                sc *= mult;
            }
        }
        // Build concise snippet around first matching term
        std::string lower = notes[i].content;
        for (char & c : lower) if ((unsigned char) c < 0x80) c = (char) std::tolower((unsigned char) c);
        size_t at = std::string::npos;
        for (const auto & qt : qterms) {
            const size_t f = lower.find(qt);
            if (f != std::string::npos && f < at) at = f;
        }
        if (at == std::string::npos) at = 0;
        const size_t b = at > 60 ? at - 60 : 0;
        std::string snip = notes[i].content.substr(b, 200);
        for (char & c : snip) if (c == '\n') c = ' ';
        hits.push_back({notes[i].slug, notes[i].title,
                        (b ? "..." : "") + trim_str(snip) + (b + 200 < notes[i].content.size() ? "..." : ""),
                        sc, reads, ver, fail});
    }
    std::sort(hits.begin(), hits.end(), [](const BrainHit & a, const BrainHit & b) {
        return a.score != b.score ? a.score > b.score : a.slug < b.slug;
    });
    if ((int) hits.size() > k) hits.resize((size_t) k);
    return hits;
}

std::string BrainVault::snapshot(const std::string & section) const {
    std::lock_guard<std::mutex> lk(mu_);
    const auto notes = scan_notes_locked(section);
    std::ostringstream out;
    for (const auto & n : notes) {
        out << "=== " << n.slug << ".md ===\n" << n.content;
        if (!n.content.empty() && n.content.back() != '\n') out << "\n";
        out << "\n";
    }
    return out.str();
}

// ---- Stage 1 Zero-Token Deterministic Auditor (meditate) --------------------------------------------------------

BrainAuditReport BrainVault::audit(const std::string & workspace_dir, int min_sessions_for_stale) const {
    std::lock_guard<std::mutex> lk(mu_);
    BrainAuditReport rep;
    const auto notes = scan_notes_locked();
    rep.total_notes = (int) notes.size();

    std::set<std::string> all_slugs;
    for (const auto & n : notes) all_slugs.insert(n.slug);

    // Collect every referenced link across index.md and all notes
    std::set<std::string> referenced;
    std::string idx_text;
    if (read_file_raw(dir_ + "/index.md", &idx_text)) {
        for (const auto & l : extract_wikilinks(idx_text)) referenced.insert(l);
    }
    for (const auto & n : notes) {
        for (const auto & l : n.links) referenced.insert(l);
    }

    // 1. Orphaned, broken links, verbose, stale, missing workspace paths
    std::vector<std::set<std::string>> term_sets(notes.size());
    for (size_t i = 0; i < notes.size(); ++i) {
        const auto & n = notes[i];
        const auto ts = MemoryStore::terms(n.content);
        term_sets[i].insert(ts.begin(), ts.end());

        // Orphan check
        if (!referenced.count(n.slug)) {
            rep.orphaned++;
            rep.items.push_back({n.slug, "orphaned", "not linked from index.md or any other brain note", "index"});
        }
        // Broken link check
        for (const auto & l : n.links) {
            std::string resolved;
            if (!resolve_slug_locked(l, &resolved)) {
                rep.broken_links++;
                rep.items.push_back({n.slug, "broken_link", "wikilink [[" + l + "]] target does not exist", "fix_link"});
            }
        }
        // Verbosity check (skip index files)
        if (n.slug != "principles" && n.slug != "plans/index" && n.lines > cfg_.max_note_lines) {
            rep.verbose++;
            rep.items.push_back({n.slug, "verbose",
                                 std::to_string(n.lines) + " lines exceeds quality bar (" + std::to_string(cfg_.max_note_lines) + ")",
                                 "condense"});
        }
        // Stale / low-value telemetry check (never flag starter principles as unread-stale)
        if (n.section != "principles" && n.slug != "principles" && n.slug != "plans/index") {
            auto mit = meta_.find(n.slug);
            const uint64_t reads = mit != meta_.end() ? mit->second.reads : 0;
            const uint64_t ver = mit != meta_.end() ? mit->second.verified_outcomes : 0;
            const uint64_t fail = mit != meta_.end() ? mit->second.failed_outcomes : 0;
            if (fail >= 3 && ver == 0) {
                rep.stale++;
                rep.items.push_back({n.slug, "stale",
                                     "associated with " + std::to_string(fail) + " failed outcomes and 0 verified outcomes",
                                     "prune"});
            } else if ((int) total_sessions_observed_ >= min_sessions_for_stale && reads == 0) {
                rep.stale++;
                rep.items.push_back({n.slug, "stale",
                                     "0 reads across " + std::to_string(total_sessions_observed_) + " observed sessions",
                                     "prune"});
            }
        }
        // Codebase path existence check (only when workspace_dir provided)
        if (!workspace_dir.empty() && n.section == "codebase") {
            size_t pos = 0;
            while ((pos = n.content.find('`', pos)) != std::string::npos) {
                const size_t end = n.content.find('`', pos + 1);
                if (end == std::string::npos) break;
                const std::string token = n.content.substr(pos + 1, end - pos - 1);
                pos = end + 1;
                if (token.find(' ') == std::string::npos &&
                    (token.rfind("src/", 0) == 0 || token.rfind("include/", 0) == 0 || token.rfind("scripts/", 0) == 0 || token.rfind("tests/", 0) == 0) &&
                    token.find('*') == std::string::npos) {
                    std::error_code ec;
                    if (!fs::exists(fs::path(workspace_dir) / token, ec)) {
                        rep.missing_paths++;
                        rep.items.push_back({n.slug, "missing_path",
                                             "referenced path `" + token + "` no longer exists in workspace",
                                             "update"});
                        break;
                    }
                }
            }
        }
    }

    // 2. Pairwise redundancy check (lexical Jaccard >= 0.65 on non-index notes)
    for (size_t i = 0; i < notes.size(); ++i) {
        if (notes[i].slug == "principles" || notes[i].slug == "plans/index" || term_sets[i].size() < 8) continue;
        for (size_t j = i + 1; j < notes.size(); ++j) {
            if (notes[j].slug == "principles" || notes[j].slug == "plans/index" || term_sets[j].size() < 8) continue;
            size_t inter = 0;
            for (const auto & t : term_sets[i]) if (term_sets[j].count(t)) inter++;
            const size_t uni = term_sets[i].size() + term_sets[j].size() - inter;
            const double jaccard = uni > 0 ? (double) inter / (double) uni : 0.0;
            if (jaccard >= 0.65) {
                rep.redundant++;
                char buf[96];
                std::snprintf(buf, sizeof(buf), "high lexical overlap (Jaccard %.2f) with [[%s]]", jaccard, notes[i].slug.c_str());
                rep.items.push_back({notes[j].slug, "redundant", buf, "merge"});
            }
        }
    }

    rep.early_exit = (int) rep.items.size() < cfg_.audit_early_exit;
    return rep;
}

std::string BrainAuditReport::render() const {
    std::ostringstream out;
    out << "## Audit Results — Brain\n"
        << "- " << items.size() << " items flagged across " << total_notes << " notes ("
        << orphaned << " orphaned, " << broken_links << " broken_links, "
        << verbose << " verbose, " << redundant << " redundant, "
        << stale << " stale, " << missing_paths << " missing_paths)\n"
        << "- Early-exit gate: " << (early_exit ? "TRIGGERED (skip LLM review)" : "OPEN (eligible for LLM review)") << "\n";
    for (const auto & it : items) {
        out << "- [" << it.category << "] [[" << it.slug << "]]: " << it.reason << " -> " << it.action << "\n";
    }
    return out.str();
}

// ---- Native Cross-Session Historical Miner (ruminate) -----------------------------------------------------------

RuminateReport BrainVault::ruminate_scan(const std::string & data_dir, const ExperienceStore * exp, int min_freq) const {
    RuminateReport rep;
    struct Agg {
        std::string kind;
        std::string sample;
        std::set<std::string> sessions;
    };
    std::map<std::string, Agg> groups;
    auto record = [&](const std::string & kind, const std::string & text, const std::string & sess_id) {
        const std::string sig = normalize_signature(text);
        if (sig.size() < 12) return;
        const std::string key = kind + "|" + sig;
        auto & a = groups[key];
        if (a.kind.empty()) {
            a.kind = kind;
            a.sample = trim_str(text).substr(0, 240);
        }
        a.sessions.insert(sess_id);
    };

    // 1. Scan HOUSHO data_dir/*/memory/segments.log and data_dir/*/session.json
    std::error_code ec;
    if (!data_dir.empty() && fs::exists(data_dir, ec)) {
        for (const auto & ent : fs::directory_iterator(data_dir, ec)) {
            if (!ent.is_directory(ec)) continue;
            const std::string sid = ent.path().filename().string();
            if (sid == "ledger" || sid == "brain" || sid == "experience" || sid[0] == '.') continue;
            bool touched = false;

            const fs::path mem_dir = ent.path() / "memory";
            if (fs::exists(mem_dir / "segments.log", ec)) {
                touched = true;
                try {
                    MemoryStore ms(mem_dir.string());
                    const MemoryStats st = ms.stats();
                    for (Addr a = 1; a <= st.segments; ++a) {
                        Segment seg;
                        if (!ms.read(a, &seg)) continue;
                        if (seg.kind == Kind::Error) {
                            record("error", seg.text, sid);
                        } else if (seg.kind == Kind::TestResult &&
                                   (seg.text.find("FAIL") != std::string::npos || seg.text.find("exit 1") != std::string::npos ||
                                    seg.text.find("error") != std::string::npos)) {
                            record("tool_failure", seg.text, sid);
                        } else if (seg.kind == Kind::User && looks_like_correction(seg.text)) {
                            record("correction", seg.text, sid);
                        }
                    }
                } catch (...) {}
            }

            const fs::path sess_json = ent.path() / "session.json";
            if (fs::exists(sess_json, ec)) {
                touched = true;
                std::string raw;
                if (read_file_raw(sess_json.string(), &raw)) {
                    try {
                        json j = json::parse(raw);
                        if (j.contains("result") && j["result"].contains("errors") && j["result"]["errors"].is_array()) {
                            for (const auto & err : j["result"]["errors"]) {
                                if (err.is_string()) record("error", err.get<std::string>(), sid);
                            }
                        }
                    } catch (...) {}
                }
            }
            if (touched) rep.sessions_scanned++;
        }
    }

    // 2. Scan ExperienceStore records (if provided)
    if (exp) {
        for (const auto & e : exp->all()) {
            rep.experiences_scanned++;
            const std::string sid = "exp#" + std::to_string(e.id);
            for (const auto & err : e.errors) record("error", err, sid);
            for (const auto & f : e.steps_failed) record("tool_failure", f, sid);
            if (!e.lesson.empty()) record("lesson", e.lesson, sid);
        }
    }

    // 3. Filter by frequency & cross-reference against existing BrainVault notes
    for (const auto & kv : groups) {
        const auto & a = kv.second;
        if ((int) a.sessions.size() < std::max(1, min_freq)) continue;
        const size_t sep = kv.first.find('|');
        const std::string sig = sep == std::string::npos ? kv.first : kv.first.substr(sep + 1);
        const auto hits = search(a.sample, 1);
        bool known = false;
        if (!hits.empty() && hits[0].score >= 3.5) {
            BrainNote top_note;
            if (const_cast<BrainVault *>(this)->read_note(hits[0].slug, &top_note, false)) {
                const auto pterms = MemoryStore::terms(a.sample);
                const auto nterms = MemoryStore::terms(top_note.title + " " + top_note.content);
                const std::set<std::string> ps(pterms.begin(), pterms.end());
                const std::set<std::string> ns(nterms.begin(), nterms.end());
                size_t shared = 0;
                for (const auto & t : ps) if (ns.count(t)) shared++;
                if (shared >= 2 && ps.size() > 0 && (double) shared / (double) ps.size() >= 0.40) known = true;
            }
        }
        RuminatePattern p;
        p.kind = a.kind;
        p.signature = sig;
        p.sample = a.sample;
        p.count = (int) a.sessions.size();
        p.sessions.assign(a.sessions.begin(), a.sessions.end());
        p.already_in_brain = known;
        rep.patterns.push_back(std::move(p));
    }
    std::sort(rep.patterns.begin(), rep.patterns.end(), [](const RuminatePattern & a, const RuminatePattern & b) {
        if (a.already_in_brain != b.already_in_brain) return !a.already_in_brain;
        return a.count != b.count ? a.count > b.count : a.signature < b.signature;
    });
    return rep;
}

std::string RuminateReport::render() const {
    std::ostringstream out;
    out << "## Ruminate Scan\n"
        << "- Scanned: " << sessions_scanned << " sessions, " << experiences_scanned << " experience records\n"
        << "- Recurring patterns found: " << patterns.size() << "\n";
    for (const auto & p : patterns) {
        out << "- [" << p.kind << ", freq=" << p.count << (p.already_in_brain ? ", already_in_brain" : ", NEW")
            << "] " << p.sample << "\n";
    }
    return out.str();
}

// ---- Outcome Telemetry & Reflection Parsing --------------------------------------------------------------------

bool BrainVault::record_session_outcome(const std::vector<std::string> & read_slugs, const std::string & outcome) {
    std::lock_guard<std::mutex> lk(mu_);
    if (frozen_ || !cfg_.telemetry) return false;
    total_sessions_observed_++;
    std::set<std::string> uniq;
    for (const auto & raw : read_slugs) {
        std::string slug;
        if (resolve_slug_locked(raw, &slug) && slug != "index") uniq.insert(slug);
    }
    for (const auto & slug : uniq) {
        auto & m = meta_[slug];
        if (outcome == "verified") m.verified_outcomes++;
        else if (outcome == "failed") m.failed_outcomes++;
    }
    save_meta_locked();
    return true;
}

std::vector<ReflectionAction> BrainVault::parse_reflection(const std::string & reply) {
    std::vector<ReflectionAction> out;
    if (trim_str(reply) == "NONE") return out;
    size_t pos = 0;
    while ((pos = reply.find("ITEM", pos)) != std::string::npos) {
        size_t end = reply.find("END_ITEM", pos + 4);
        if (end == std::string::npos) end = reply.size();
        const std::string block = reply.substr(pos + 4, end - (pos + 4));
        pos = end < reply.size() ? end + 8 : reply.size();

        auto field = [&](const char * name, const char * next) -> std::string {
            const size_t a = block.find(name);
            if (a == std::string::npos) return {};
            const size_t b = next ? block.find(next, a + strlen(name)) : std::string::npos;
            return trim_str(block.substr(a + strlen(name), b == std::string::npos ? std::string::npos : b - (a + strlen(name))));
        };
        std::string route = field("ROUTE:", "SLUG:");
        for (char & c : route) c = (char) std::toupper((unsigned char) c);
        std::string slug = normalize_slug(field("SLUG:", "CONTENT:"));
        std::string content = field("CONTENT:", nullptr);
        if (route.empty() || slug.empty() || content.empty()) continue;
        // Enforce section prefix based on 4-way routing (encode-lessons-in-structure)
        if (route == "PRINCIPLE" && section_of(slug) != "principles") slug = "principles/" + slug;
        else if (route == "RULE" && section_of(slug) != "rules") slug = "rules/" + slug;
        else if (route == "BACKLOG" && section_of(slug) != "backlog") slug = "backlog/" + slug;
        else if (route == "BRAIN" && section_of(slug).empty()) slug = "codebase/" + slug;
        if (valid_slug(slug)) out.push_back({route, slug, content});
    }
    return out;
}

std::vector<std::string> BrainVault::apply_reflection(const std::vector<ReflectionAction> & actions,
                                                      const std::string & source_session) {
    std::vector<std::string> written;
    for (const auto & act : actions) {
        if (write_note(act.slug, act.content, source_session)) {
            written.push_back(act.slug);
        }
    }
    return written;
}

// ---- Freeze, Digest & Stats ------------------------------------------------------------------------------------

std::string BrainVault::digest_locked() const {
    const auto notes = scan_notes_locked();
    uint64_t a = 1469598103934665603ull, b = 0x9e3779b97f4a7c15ull;
    for (const auto & n : notes) {
        a = fnv64(n.slug + "\n" + n.content, a);
        b = fnv64(n.content, b ^ a);
    }
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%zu-%016llx%016llx", notes.size(), (unsigned long long) a, (unsigned long long) b);
    return buf;
}

std::string BrainVault::digest() const {
    std::lock_guard<std::mutex> lk(mu_);
    return digest_locked();
}

std::string BrainVault::index_digest() const {
    std::lock_guard<std::mutex> lk(mu_);
    std::string idx;
    read_file_raw(dir_ + "/index.md", &idx);
    uint64_t h = fnv64(idx, 1469598103934665603ull);
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%016llx", (unsigned long long) h);
    return buf;
}

std::string BrainVault::freeze() {
    std::lock_guard<std::mutex> lk(mu_);
    const std::string d = digest_locked();
    frozen_ = true;
    write_file_atomic(dir_ + "/FROZEN", d + "\n");
    return d;
}

bool BrainVault::frozen() const {
    std::lock_guard<std::mutex> lk(mu_);
    return frozen_;
}

BrainStats BrainVault::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    BrainStats st;
    const auto notes = scan_notes_locked();
    st.notes = notes.size();
    for (const auto & n : notes) {
        if (n.section == "principles") st.principles++;
        else if (n.section == "codebase") st.codebase++;
        else if (n.section == "rules") st.rules++;
        else if (n.section == "plans") st.plans++;
        else if (n.section == "backlog") st.backlog++;
        else st.other++;
    }
    for (const auto & kv : meta_) st.total_reads += kv.second.reads;
    st.total_writes = total_writes_;
    st.total_deletes = total_deletes_;
    st.index_rebuilds = index_rebuilds_;
    st.frozen = frozen_;
    st.digest = digest_locked();
    std::string idx;
    read_file_raw(dir_ + "/index.md", &idx);
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%016llx", (unsigned long long) fnv64(idx, 1469598103934665603ull));
    st.index_digest = buf;
    return st;
}

std::string BrainVault::render_hits(const std::vector<BrainHit> & hits) {
    if (hits.empty()) return "no matching brain notes";
    std::ostringstream out;
    for (const auto & h : hits) {
        char sc[32];
        std::snprintf(sc, sizeof(sc), "%.2f", h.score);
        out << "[[" << h.slug << "]] (" << h.title << ", score " << sc;
        if (h.reads || h.verified || h.failed) {
            out << ", reads=" << h.reads << ", ok=" << h.verified << ", fail=" << h.failed;
        }
        out << ")\n  " << h.snippet << "\n";
    }
    return out.str();
}

std::string BrainVault::render_note(const BrainNote & n, size_t max_chars) {
    std::string s = "=== [[" + n.slug + "]] (" + std::to_string(n.lines) + " lines) ===\n" + n.content;
    if (s.size() > max_chars) s = s.substr(0, max_chars) + "\n[... truncated ...]\n";
    return s;
}

}  // namespace housho
