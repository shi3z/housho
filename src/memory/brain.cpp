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

std::string lower_ascii(std::string s) {
    for (char & c : s) if ((unsigned char) c < 0x80) c = (char) std::tolower((unsigned char) c);
    return s;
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

std::string type_from_section(const std::string & sec) {
    if (sec == "principles") return "principle";
    if (sec == "experiments") return "experiment";
    if (sec == "failures") return "failure";
    if (sec == "decisions") return "decision";
    if (sec == "hypotheses") return "hypothesis";
    if (sec == "hardware") return "hardware";
    if (sec == "preferences") return "preference";
    if (sec == "projects") return "project";
    if (sec == "rules") return "rule";
    if (sec == "plans") return "plan";
    if (sec == "backlog") return "backlog";
    if (sec == "archive") return "archive";
    return "knowledge";
}

std::string capitalize(const std::string & s) {
    if (s.empty()) return s;
    std::string out = s;
    out[0] = (char) std::toupper((unsigned char) out[0]);
    return out;
}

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
    const std::string low = lower_ascii(text);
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

std::vector<std::string> parse_yaml_inline_list(const std::string & val) {
    std::vector<std::string> out;
    std::string s = trim_str(val);
    if (s.size() >= 2 && s.front() == '[' && s.back() == ']') {
        s = s.substr(1, s.size() - 2);
    }
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        item = trim_str(item);
        if (item.size() >= 2 && ((item.front() == '"' && item.back() == '"') || (item.front() == '\'' && item.back() == '\''))) {
            item = item.substr(1, item.size() - 2);
        }
        if (!item.empty()) out.push_back(item);
    }
    return out;
}

std::string format_yaml_inline_list(const std::vector<std::string> & v) {
    std::ostringstream out;
    out << "[";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) out << ", ";
        out << v[i];
    }
    out << "]";
    return out.str();
}

// Detect hardware mentions in a query so hardware-tagged notes don't get mixed across GPUs.
std::string detect_hardware_cue(const std::string & q) {
    const std::string low = lower_ascii(q);
    if (low.find("a100") != std::string::npos) return "a100";
    if (low.find("gx10") != std::string::npos || low.find("gb10") != std::string::npos) return "gx10";
    if (low.find("b60") != std::string::npos || low.find("arc pro") != std::string::npos) return "b60";
    if (low.find("m3 ultra") != std::string::npos || low.find("apple silicon") != std::string::npos || low.find("ane") != std::string::npos) return "m3";
    if (low.find("4090") != std::string::npos) return "4090";
    if (low.find("a6000") != std::string::npos) return "a6000";
    return "";
}

struct StarterPrinciple {
    const char * slug;
    const char * group;
    const char * body;
};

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

bool BrainVault::valid_status(const std::string & s) {
    return s == "hypothesis" || s == "observed" || s == "verified" || s == "disputed" || s == "obsolete" || s == "archived";
}

bool BrainVault::valid_scope(const std::string & s) {
    return s == "session" || s == "project" || s == "user" || s == "shared";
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

std::string BrainVault::serialize_frontmatter(const BrainNote & n) {
    std::ostringstream out;
    out << "---\n";
    if (!n.id.empty()) out << "id: " << n.id << "\n";
    out << "type: " << (n.type.empty() ? type_from_section(n.section) : n.type) << "\n";
    out << "status: " << (valid_status(n.status) ? n.status : std::string("observed")) << "\n";
    out << "scope: " << (valid_scope(n.scope) ? n.scope : std::string("user")) << "\n";
    if (!n.project.empty()) out << "project: " << n.project << "\n";
    if (!n.hardware.empty()) out << "hardware: " << n.hardware << "\n";
    if (!n.model.empty()) out << "model: " << n.model << "\n";
    if (n.created_at_ms) out << "created_at: " << n.created_at_ms << "\n";
    if (n.updated_at_ms) out << "updated_at: " << n.updated_at_ms << "\n";
    if (n.last_verified_at_ms) out << "last_verified_at: " << n.last_verified_at_ms << "\n";
    if (n.last_used_at_ms) out << "last_used_at: " << n.last_used_at_ms << "\n";
    out << "evidence_count: " << n.evidence_count << "\n";
    out << "success_count: " << n.success_count << "\n";
    out << "failure_count: " << n.failure_count << "\n";
    if (n.pinned) out << "pinned: true\n";
    if (n.disabled) out << "disabled: true\n";
    if (!n.sources.empty()) {
        out << "sources:\n";
        for (const auto & src : n.sources) {
            out << "- session_id: " << src.session_id << " | event_id: " << src.event_id << " | kind: " << src.kind << "\n";
        }
    } else {
        out << "sources: []\n";
    }
    out << "supersedes: " << format_yaml_inline_list(n.supersedes) << "\n";
    out << "contradicts: " << format_yaml_inline_list(n.contradicts) << "\n";
    out << "---\n";
    return out.str();
}

bool BrainVault::parse_frontmatter(const std::string & raw, BrainNote * out, std::string * body_out) {
    if (raw.rfind("---\n", 0) != 0) {
        if (body_out) *body_out = raw;
        return false;
    }
    const size_t end = raw.find("\n---\n", 4);
    if (end == std::string::npos) {
        if (body_out) *body_out = raw;
        return false;
    }
    const std::string fm = raw.substr(4, end - 4);
    if (body_out) *body_out = raw.substr(end + 5);
    if (!out) return true;

    std::istringstream in(fm);
    std::string line;
    bool in_sources = false;
    while (std::getline(in, line)) {
        const std::string t = trim_str(line);
        if (t.empty()) continue;
        if (in_sources && t.rfind("- ", 0) == 0) {
            MemorySource src;
            const std::string rest = t.substr(2);
            std::stringstream ss(rest);
            std::string part;
            while (std::getline(ss, part, '|')) {
                const size_t c = part.find(':');
                if (c == std::string::npos) continue;
                const std::string k = trim_str(part.substr(0, c));
                const std::string v = trim_str(part.substr(c + 1));
                if (k == "session_id") src.session_id = v;
                else if (k == "event_id") src.event_id = (uint64_t) std::strtoull(v.c_str(), nullptr, 10);
                else if (k == "kind") src.kind = v;
            }
            if (!src.session_id.empty() || src.event_id) out->sources.push_back(std::move(src));
            continue;
        }
        in_sources = false;
        const size_t c = t.find(':');
        if (c == std::string::npos) continue;
        const std::string k = trim_str(t.substr(0, c));
        const std::string v = trim_str(t.substr(c + 1));
        if (k == "id") out->id = v;
        else if (k == "type") out->type = v;
        else if (k == "status" && valid_status(v)) out->status = v;
        else if (k == "scope" && valid_scope(v)) out->scope = v;
        else if (k == "project") out->project = v;
        else if (k == "hardware") out->hardware = v;
        else if (k == "model") out->model = v;
        else if (k == "created_at") out->created_at_ms = std::atoll(v.c_str());
        else if (k == "updated_at") out->updated_at_ms = std::atoll(v.c_str());
        else if (k == "last_verified_at") out->last_verified_at_ms = std::atoll(v.c_str());
        else if (k == "last_used_at") out->last_used_at_ms = std::atoll(v.c_str());
        else if (k == "evidence_count") out->evidence_count = std::atoi(v.c_str());
        else if (k == "success_count") out->success_count = std::atoi(v.c_str());
        else if (k == "failure_count") out->failure_count = std::atoi(v.c_str());
        else if (k == "pinned") out->pinned = (v == "true" || v == "1");
        else if (k == "disabled") out->disabled = (v == "true" || v == "1");
        else if (k == "sources") { in_sources = v.empty(); }
        else if (k == "supersedes") out->supersedes = parse_yaml_inline_list(v);
        else if (k == "contradicts") out->contradicts = parse_yaml_inline_list(v);
    }
    return true;
}

// ---- BrainVault core & in-memory inverted index ----------------------------------------------------------------

BrainVault::BrainVault(const std::string & dir, BrainConfig cfg) : dir_(dir), cfg_(cfg) {
    fs::create_directories(dir_);
    frozen_ = fs::exists(dir_ + "/FROZEN");
    load_meta_locked();
    rebuild_cache_locked();
    if (cfg_.seed_principles && !frozen_) {
        seed_starter_principles();
    } else if (cfg_.auto_index && !frozen_ && !fs::exists(dir_ + "/index.md")) {
        rebuild_index_locked();
    }
}

std::string BrainVault::path_for(const std::string & slug) const { return dir_ + "/" + slug + ".md"; }

std::string BrainVault::next_id_locked() {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "mem_%08llu", (unsigned long long) next_id_seq_++);
    return buf;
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
    if (::rename(tmp.c_str(), path.c_str()) != 0) { ::unlink(tmp.c_str()); return false; }
    return true;
}

void BrainVault::load_meta_locked() {
    meta_.clear();
    std::string raw;
    if (!read_file_raw(dir_ + "/.brain_meta.json", &raw)) return;
    try {
        const json j = json::parse(raw);
        total_sessions_observed_ = j.value("total_sessions_observed", (uint64_t) 0);
        next_id_seq_ = std::max<uint64_t>(1, j.value("next_id_seq", (uint64_t) 1));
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
                m.pinned = v.value("pinned", false);
                m.disabled = v.value("disabled", false);
                m.original_slug = v.value("original_slug", std::string());
                meta_[it.key()] = std::move(m);
            }
        }
    } catch (...) {}
}

void BrainVault::save_meta_locked() const {
    if (!cfg_.telemetry) return;
    json notes = json::object();
    for (const auto & kv : meta_) {
        const auto & m = kv.second;
        notes[kv.first] = {
            {"reads", m.reads}, {"sessions_used", m.sessions_used},
            {"verified_outcomes", m.verified_outcomes}, {"failed_outcomes", m.failed_outcomes},
            {"last_read_ms", m.last_read_ms}, {"updated_ms", m.updated_ms},
            {"source_session", m.source_session}, {"pinned", m.pinned},
            {"disabled", m.disabled}, {"original_slug", m.original_slug}
        };
    }
    json j = {{"schema", "housho-brain-meta-2"}, {"total_sessions_observed", total_sessions_observed_},
              {"next_id_seq", next_id_seq_}, {"notes", notes}};
    write_file_atomic(dir_ + "/.brain_meta.json", j.dump(1) + "\n");
}

void BrainVault::index_doc_locked(const BrainNote & note) {
    remove_doc_locked(note.slug);
    CachedDoc cd;
    cd.note = note;
    const std::string corpus = note.slug + " " + note.title + " " + note.title + " " +
                               note.project + " " + note.hardware + " " + note.model + "\n" + note.content;
    const auto ts = MemoryStore::terms(corpus);
    cd.doc_len = (uint32_t) ts.size();
    total_doc_terms_ += cd.doc_len;
    for (const auto & t : ts) {
        if (cd.tf[t] < 65535) cd.tf[t]++;
    }
    for (const auto & kv : cd.tf) {
        inv_[kv.first].push_back(note.slug);
    }
    docs_[note.slug] = std::move(cd);
}

void BrainVault::remove_doc_locked(const std::string & slug) {
    auto it = docs_.find(slug);
    if (it == docs_.end()) return;
    if (total_doc_terms_ >= it->second.doc_len) total_doc_terms_ -= it->second.doc_len;
    for (const auto & kv : it->second.tf) {
        auto iit = inv_.find(kv.first);
        if (iit == inv_.end()) continue;
        auto & vec = iit->second;
        vec.erase(std::remove(vec.begin(), vec.end(), slug), vec.end());
        if (vec.empty()) inv_.erase(iit);
    }
    docs_.erase(it);
}

void BrainVault::rebuild_cache_locked() {
    docs_.clear();
    inv_.clear();
    total_doc_terms_ = 0;
    std::error_code ec;
    if (!fs::exists(dir_, ec)) return;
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
        std::string raw;
        if (!read_file_raw(p.string(), &raw)) continue;
        BrainNote n;
        n.slug = slug;
        n.section = section_of(slug);
        n.type = type_from_section(n.section);
        if (n.section == "hypotheses") n.status = "hypothesis";
        else if (n.section == "archive") n.status = "archived";
        else if (n.section == "principles") { n.status = "verified"; n.scope = "shared"; }
        std::string body;
        parse_frontmatter(raw, &n, &body);
        n.content = std::move(body);
        n.title = extract_title(n.content, slug);
        n.links = extract_wikilinks(n.content);
        n.lines = count_lines(n.content);
        struct stat sb;
        if (::stat(p.string().c_str(), &sb) == 0) n.mtime_ms = (int64_t) sb.st_mtime * 1000LL;
        auto mit = meta_.find(slug);
        if (mit != meta_.end()) {
            if (mit->second.pinned) n.pinned = true;
            if (mit->second.disabled) n.disabled = true;
            n.success_count = std::max<int>(n.success_count, (int) mit->second.verified_outcomes);
            n.failure_count = std::max<int>(n.failure_count, (int) mit->second.failed_outcomes);
        }
        if (n.id.rfind("mem_", 0) == 0) {
            uint64_t num = std::strtoull(n.id.c_str() + 4, nullptr, 10);
            if (num >= next_id_seq_) next_id_seq_ = num + 1;
        }
        index_doc_locked(n);
    }
}

bool BrainVault::resolve_slug_locked(const std::string & raw, std::string * out_slug) const {
    const std::string norm = normalize_slug(raw);
    if (norm == "index") { *out_slug = "index"; return fs::exists(dir_ + "/index.md"); }
    if (docs_.count(norm)) { *out_slug = norm; return true; }
    if (valid_slug(norm) && fs::exists(path_for(norm))) { *out_slug = norm; return true; }
    if (norm.find('/') == std::string::npos && !norm.empty()) {
        std::vector<std::string> matches;
        for (const auto & kv : docs_) {
            const size_t p = kv.first.rfind('/');
            const std::string base = p == std::string::npos ? kv.first : kv.first.substr(p + 1);
            if (base == norm) matches.push_back(kv.first);
        }
        if (matches.size() == 1) { *out_slug = matches[0]; return true; }
    }
    return false;
}

void BrainVault::rebuild_principles_index_locked() {
    std::vector<std::string> pnotes;
    for (const auto & kv : docs_) {
        if (kv.second.note.section == "principles") pnotes.push_back(kv.first);
    }
    if (pnotes.empty()) return;
    std::sort(pnotes.begin(), pnotes.end());
    std::map<std::string, std::string> starter_group;
    for (const auto & sp : kStarterPrinciples) starter_group[sp.slug] = sp.group;

    std::vector<std::string> group_order = {"Core", "Architecture", "Verification", "Delegation", "Meta", "Learned"};
    std::map<std::string, std::vector<std::string>> grouped;
    for (const auto & slug : pnotes) {
        auto it = starter_group.find(slug);
        grouped[it != starter_group.end() ? it->second : std::string("Learned")].push_back(slug);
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
    BrainNote pn;
    pn.slug = "principles";
    pn.title = "Principles";
    pn.content = next;
    pn.links = extract_wikilinks(next);
    pn.lines = count_lines(next);
    index_doc_locked(pn);
}

bool BrainVault::rebuild_index_locked() {
    // Also detect any files written directly to disk outside BrainVault (e.g., orphans)
    std::error_code ec;
    std::vector<std::string> disk_slugs;
    const fs::path root(dir_);
    for (const auto & ent : fs::recursive_directory_iterator(root, ec)) {
        if (!ent.is_regular_file(ec)) continue;
        const fs::path p = ent.path();
        if (p.extension() != ".md") continue;
        const std::string fname = p.filename().string();
        if (!fname.empty() && fname[0] == '.') continue;
        std::string slug = fs::relative(p, root, ec).generic_string();
        if (slug.size() > 3 && slug.compare(slug.size() - 3, 3, ".md") == 0) slug.resize(slug.size() - 3);
        if (slug == "index") continue;
        disk_slugs.push_back(slug);
        if (!docs_.count(slug)) {
            std::string raw;
            if (read_file_raw(p.string(), &raw)) {
                BrainNote n;
                n.slug = slug;
                n.section = section_of(slug);
                n.type = type_from_section(n.section);
                std::string body;
                parse_frontmatter(raw, &n, &body);
                n.content = std::move(body);
                n.title = extract_title(n.content, slug);
                n.links = extract_wikilinks(n.content);
                n.lines = count_lines(n.content);
                index_doc_locked(n);
            }
        }
    }
    std::sort(disk_slugs.begin(), disk_slugs.end());

    // Fast-exit check for small vaults
    const bool hierarchical = (int) disk_slugs.size() > cfg_.hierarchical_threshold;
    std::string cur;
    if (!hierarchical && read_file_raw(dir_ + "/index.md", &cur)) {
        std::vector<std::string> indexed = extract_wikilinks(cur);
        std::sort(indexed.begin(), indexed.end());
        if (indexed == disk_slugs) return false;
    }

    std::map<std::string, std::vector<std::string>> by_dir;
    std::vector<std::string> standalone;
    std::set<std::string> dir_names;
    for (const auto & s : disk_slugs) {
        const std::string sec = section_of(s);
        if (!sec.empty()) dir_names.insert(sec);
    }
    for (const auto & s : disk_slugs) {
        const std::string sec = section_of(s);
        if (!sec.empty()) by_dir[sec].push_back(s);
        else if (dir_names.count(s)) by_dir[s].push_back(s);
        else standalone.push_back(s);
    }

    std::ostringstream out;
    out << "# Brain\n";
    if (hierarchical) {
        // 2-tier hierarchical index: keeps root index.md O(categories) even at 10,000+ notes!
        out << "\n## Categories (" << disk_slugs.size() << " notes total)\n";
        for (const auto & kv : by_dir) {
            out << "- **" << capitalize(kv.first) << "** (" << kv.second.size() << " notes): use `memory_list(section=\"" << kv.first << "\")` or `memory_search`\n";
        }
        // Always include pinned notes and principles index link in root
        std::vector<std::string> pinned;
        for (const auto & kv : docs_) if (kv.second.note.pinned && !kv.second.note.disabled) pinned.push_back(kv.first);
        std::sort(pinned.begin(), pinned.end());
        if (!pinned.empty()) {
            out << "\n## Pinned\n";
            for (const auto & s : pinned) out << "- [[" << s << "]]\n";
        }
        if (docs_.count("principles")) out << "\n## Principles\n- [[principles]]\n";
    } else {
        for (const auto & kv : by_dir) {
            out << "\n## " << capitalize(kv.first) << "\n";
            for (const auto & s : kv.second) out << "- [[" << s << "]]\n";
        }
        if (!standalone.empty()) {
            out << "\n## Other\n";
            for (const auto & s : standalone) out << "- [[" << s << "]]\n";
        }
    }
    out << "\n";
    const std::string next = out.str();
    if (cur == next) return false;
    if (write_file_atomic(dir_ + "/index.md", next)) {
        index_rebuilds_++;
        return true;
    }
    return false;
}

int BrainVault::seed_starter_principles() {
    std::lock_guard<std::mutex> lk(mu_);
    if (frozen_) return 0;
    int created = 0;
    const int64_t ts = now_ms();
    for (const auto & sp : kStarterPrinciples) {
        if (!fs::exists(path_for(sp.slug))) {
            BrainNote n;
            n.id = next_id_locked();
            n.slug = sp.slug;
            n.section = "principles";
            n.type = "principle";
            n.status = "verified";
            n.scope = "shared";
            n.created_at_ms = ts;
            n.updated_at_ms = ts;
            n.last_verified_at_ms = ts;
            n.evidence_count = 1;
            n.content = sp.body;
            n.title = extract_title(n.content, n.slug);
            n.links = extract_wikilinks(n.content);
            n.lines = count_lines(n.content);
            if (write_file_atomic(path_for(sp.slug), sp.body)) {
                created++;
                meta_[sp.slug].updated_ms = ts;
                index_doc_locked(n);
            }
        }
    }
    if (!fs::exists(dir_ + "/plans/index.md")) {
        write_file_atomic(dir_ + "/plans/index.md", "# Plans\n");
        BrainNote pn;
        pn.slug = "plans/index"; pn.section = "plans"; pn.title = "Plans"; pn.content = "# Plans\n"; pn.lines = 1;
        index_doc_locked(pn);
    }
    rebuild_principles_index_locked();
    if (cfg_.auto_index) rebuild_index_locked();
    save_meta_locked();
    return created;
}

bool BrainVault::write_note_locked(BrainNote note, bool allow_verified_promotion, std::string * err) {
    if (frozen_) {
        if (err) *err = "brain vault is frozen";
        return false;
    }
    if (note.slug.find("..") != std::string::npos || (!note.slug.empty() && note.slug.front() == '/')) {
        if (err) *err = "invalid brain slug (path traversal/absolute path): " + note.slug;
        return false;
    }
    note.slug = normalize_slug(note.slug);
    if (!valid_slug(note.slug)) {
        if (err) *err = "invalid brain slug: " + note.slug;
        return false;
    }
    note.section = section_of(note.slug);
    if (note.type.empty()) note.type = type_from_section(note.section);
    if (!valid_scope(note.scope)) note.scope = "user";
    if (!valid_status(note.status)) note.status = "observed";

    // Strict truth guardrail (§5 & §7):
    //   - hypotheses/ may NEVER be promoted to observed/verified (only hypothesis, disputed, obsolete, archived)
    //   - AI writes (allow_verified_promotion=false) may NEVER write status="verified"
    if (note.section == "hypotheses") {
        if (note.status != "disputed" && note.status != "obsolete" && note.status != "archived") {
            note.status = "hypothesis";
        }
    } else if (note.status == "verified" && !allow_verified_promotion) {
        note.status = "observed";
    }

    // Deduplicate independent sources by (session_id, event_id); never count ai_guess as independent evidence
    std::set<std::pair<std::string, uint64_t>> seen_src;
    std::vector<MemorySource> uniq_src;
    int real_ev = 0;
    for (const auto & src : note.sources) {
        const auto key = std::make_pair(src.session_id, src.event_id);
        if (seen_src.insert(key).second) {
            uniq_src.push_back(src);
            if (src.kind != "ai_guess") real_ev++;
        }
    }
    note.sources = std::move(uniq_src);
    if (real_ev > note.evidence_count) note.evidence_count = real_ev;

    const int64_t ts = now_ms();
    auto existing = docs_.find(note.slug);
    if (existing != docs_.end()) {
        if (note.id.empty()) note.id = existing->second.note.id;
        if (note.created_at_ms == 0) note.created_at_ms = existing->second.note.created_at_ms;
    }
    if (note.id.empty()) note.id = next_id_locked();
    if (note.created_at_ms == 0) note.created_at_ms = ts;
    note.updated_at_ms = ts;
    if (note.status == "verified" && note.last_verified_at_ms == 0) note.last_verified_at_ms = ts;

    // Strip any accidental frontmatter from content body and re-serialize cleanly if metadata is present
    std::string body = note.content;
    BrainNote parsed_tmp;
    if (parse_frontmatter(note.content, &parsed_tmp, &body)) {
        // Merge parsed fields if caller left them empty
        if (note.project.empty()) note.project = parsed_tmp.project;
        if (note.hardware.empty()) note.hardware = parsed_tmp.hardware;
        if (note.model.empty()) note.model = parsed_tmp.model;
    }
    if (!body.empty() && body.back() != '\n') body += '\n';
    body = EpisodicLog::scrub_secrets(body);
    note.content = body;
    note.title = extract_title(body, note.slug);
    note.links = extract_wikilinks(body);
    note.lines = count_lines(body);

    const std::string disk_text = serialize_frontmatter(note) + body;
    if (!write_file_atomic(path_for(note.slug), disk_text)) {
        if (err) *err = "failed to write note: " + note.slug;
        return false;
    }
    total_writes_++;
    auto & m = meta_[note.slug];
    m.updated_ms = ts;
    m.pinned = note.pinned;
    m.disabled = note.disabled;
    if (!note.sources.empty() && !note.sources.back().session_id.empty()) {
        m.source_session = note.sources.back().session_id;
    }
    index_doc_locked(note);
    if (note.section == "principles") rebuild_principles_index_locked();
    if (cfg_.auto_index) rebuild_index_locked();
    save_meta_locked();
    return true;
}

bool BrainVault::write_note(const std::string & raw_slug, const std::string & content,
                            const std::string & source_session, std::string * err) {
    std::lock_guard<std::mutex> lk(mu_);
    BrainNote n;
    n.slug = raw_slug;
    n.content = content;
    if (!source_session.empty()) n.sources.push_back({source_session, 0, "observation"});
    return write_note_locked(std::move(n), false, err);
}

bool BrainVault::write_note_structured(BrainNote note, bool allow_verified_promotion, std::string * err) {
    std::lock_guard<std::mutex> lk(mu_);
    return write_note_locked(std::move(note), allow_verified_promotion, err);
}

bool BrainVault::update_note(const std::string & raw_slug, const std::string & new_content,
                             const MemorySource * add_source, const std::string & new_status,
                             bool allow_verified, std::string * err) {
    std::lock_guard<std::mutex> lk(mu_);
    std::string slug;
    if (!resolve_slug_locked(raw_slug, &slug) || !docs_.count(slug)) {
        if (err) *err = "no such brain note: " + raw_slug;
        return false;
    }
    BrainNote n = docs_[slug].note;
    if (!new_content.empty()) n.content = new_content;
    if (add_source) n.sources.push_back(*add_source);
    if (!new_status.empty() && valid_status(new_status)) n.status = new_status;
    return write_note_locked(std::move(n), allow_verified, err);
}

bool BrainVault::verify_note(const std::string & raw_slug, const MemorySource & proof, std::string * err) {
    std::lock_guard<std::mutex> lk(mu_);
    if (frozen_) { if (err) *err = "brain vault is frozen"; return false; }
    if (proof.kind == "ai_guess") {
        if (err) *err = "cannot promote note to verified using ai_guess";
        return false;
    }
    std::string slug;
    if (!resolve_slug_locked(raw_slug, &slug) || !docs_.count(slug)) {
        if (err) *err = "no such brain note: " + raw_slug;
        return false;
    }
    BrainNote n = docs_[slug].note;
    if (n.section == "hypotheses") {
        if (err) *err = "hypotheses/ notes cannot be marked verified in-place; move/write to experiments/ or knowledge/ with supersedes";
        return false;
    }
    n.sources.push_back(proof);
    n.status = "verified";
    n.last_verified_at_ms = now_ms();
    return write_note_locked(std::move(n), true, err);
}

bool BrainVault::link_notes(const std::string & from_raw, const std::string & to_raw,
                            const std::string & relation, std::string * err) {
    std::lock_guard<std::mutex> lk(mu_);
    if (frozen_) { if (err) *err = "brain vault is frozen"; return false; }
    std::string a, b;
    if (!resolve_slug_locked(from_raw, &a) || !resolve_slug_locked(to_raw, &b) || !docs_.count(a) || !docs_.count(b)) {
        if (err) *err = "both notes must exist to link";
        return false;
    }
    BrainNote na = docs_[a].note;
    BrainNote nb = docs_[b].note;
    if (relation == "contradicts") {
        if (std::find(na.contradicts.begin(), na.contradicts.end(), b) == na.contradicts.end()) na.contradicts.push_back(b);
        if (std::find(nb.contradicts.begin(), nb.contradicts.end(), a) == nb.contradicts.end()) nb.contradicts.push_back(a);
        if (na.status == "verified" || na.status == "observed") na.status = "disputed";
        if (nb.status == "verified" || nb.status == "observed") nb.status = "disputed";
        return write_note_locked(na, true, err) && write_note_locked(nb, true, err);
    } else if (relation == "supersedes") {
        if (std::find(na.supersedes.begin(), na.supersedes.end(), b) == na.supersedes.end()) na.supersedes.push_back(b);
        nb.status = "obsolete";
        return write_note_locked(na, na.status == "verified", err) && write_note_locked(nb, false, err);
    } else {
        if (na.content.find("[[" + b + "]]") == std::string::npos) {
            na.content += "\n- Related: [[" + b + "]]\n";
        }
        return write_note_locked(na, na.status == "verified", err);
    }
}

bool BrainVault::archive_note(const std::string & raw_slug, const std::string & reason, std::string * err) {
    std::lock_guard<std::mutex> lk(mu_);
    if (frozen_) { if (err) *err = "brain vault is frozen"; return false; }
    std::string slug;
    if (!resolve_slug_locked(raw_slug, &slug) || !docs_.count(slug)) {
        if (err) *err = "no such brain note: " + raw_slug;
        return false;
    }
    if (section_of(slug) == "archive") return true;
    BrainNote n = docs_[slug].note;
    std::string flat = slug;
    std::replace(flat.begin(), flat.end(), '/', '-');
    const std::string arch_slug = "archive/" + flat;
    n.slug = arch_slug;
    n.section = "archive";
    n.status = "archived";
    if (!reason.empty()) n.content += "\n- Archived reason: " + reason + "\n";

    std::error_code ec;
    fs::remove(path_for(slug), ec);
    remove_doc_locked(slug);
    meta_[arch_slug] = meta_[slug];
    meta_[arch_slug].original_slug = slug;
    meta_.erase(slug);
    return write_note_locked(std::move(n), false, err);
}

bool BrainVault::restore_note(const std::string & archived_slug, std::string * err) {
    std::lock_guard<std::mutex> lk(mu_);
    if (frozen_) { if (err) *err = "brain vault is frozen"; return false; }
    std::string slug;
    if (!resolve_slug_locked(archived_slug, &slug) || !docs_.count(slug)) {
        if (err) *err = "no such archived note: " + archived_slug;
        return false;
    }
    BrainNote n = docs_[slug].note;
    std::string target = meta_[slug].original_slug;
    if (target.empty()) {
        const size_t p = slug.find('/');
        target = "knowledge/" + (p == std::string::npos ? slug : slug.substr(p + 1));
    }
    std::error_code ec;
    fs::remove(path_for(slug), ec);
    remove_doc_locked(slug);
    n.slug = target;
    n.section = section_of(target);
    n.status = "observed";
    n.disabled = false;
    meta_[target] = meta_[slug];
    meta_[target].disabled = false;
    meta_.erase(slug);
    return write_note_locked(std::move(n), false, err);
}

bool BrainVault::set_pinned(const std::string & raw_slug, bool pinned, std::string * err) {
    std::lock_guard<std::mutex> lk(mu_);
    if (frozen_) { if (err) *err = "brain vault is frozen"; return false; }
    std::string slug;
    if (!resolve_slug_locked(raw_slug, &slug) || !docs_.count(slug)) {
        if (err) *err = "no such brain note";
        return false;
    }
    BrainNote n = docs_[slug].note;
    n.pinned = pinned;
    return write_note_locked(std::move(n), n.status == "verified", err);
}

bool BrainVault::set_disabled(const std::string & raw_slug, bool disabled, std::string * err) {
    std::lock_guard<std::mutex> lk(mu_);
    if (frozen_) { if (err) *err = "brain vault is frozen"; return false; }
    std::string slug;
    if (!resolve_slug_locked(raw_slug, &slug) || !docs_.count(slug)) {
        if (err) *err = "no such brain note";
        return false;
    }
    BrainNote n = docs_[slug].note;
    n.disabled = disabled;
    return write_note_locked(std::move(n), n.status == "verified", err);
}

bool BrainVault::write_hypothesis(const DreamHypothesis & h, std::string * err) {
    std::lock_guard<std::mutex> lk(mu_);
    if (frozen_) { if (err) *err = "brain vault is frozen"; return false; }
    if (h.hypothesis.empty() || h.falsifiable_condition.empty() || h.verification_method.empty()) {
        if (err) *err = "hypothesis requires hypothesis, falsifiable_condition, and verification_method";
        return false;
    }
    // Deduplication Layer 1: normalized body hash (whitespace/case/punctuation insensitive)
    // + full-text Jaccard similarity against existing hypotheses/ & experiments/.
    auto norm_fnv64 = [](const std::string & s) -> uint64_t {
        uint64_t hval = 14695981039346656037ULL;
        bool prev_sp = true;
        for (unsigned char c : s) {
            if (std::isalnum(c)) {
                hval ^= (uint64_t) std::tolower(c);
                hval *= 1099511628211ULL;
                prev_sp = false;
            } else if (!prev_sp) {
                hval ^= (uint64_t) ' ';
                hval *= 1099511628211ULL;
                prev_sp = true;
            }
        }
        return hval;
    };
    auto extract_rationale_body = [](const std::string & md) -> std::string {
        const size_t pos = md.find("## Rationale");
        if (pos == std::string::npos) return md;
        const size_t end = md.find("\n## Falsifiable Condition", pos);
        return end == std::string::npos ? md.substr(pos + 12) : md.substr(pos + 12, end - (pos + 12));
    };
    const uint64_t cand_rat_hash = norm_fnv64(h.rationale.empty() ? h.hypothesis : h.rationale);
    const auto qterms = MemoryStore::terms(h.hypothesis + " " + h.rationale);
    const std::set<std::string> qs(qterms.begin(), qterms.end());
    for (const auto & kv : docs_) {
        if (kv.second.note.section != "hypotheses" && kv.second.note.section != "experiments") continue;
        if (kv.second.note.section == "hypotheses") {
            const uint64_t ex_hash = norm_fnv64(extract_rationale_body(kv.second.note.content));
            if (ex_hash == cand_rat_hash) {
                if (err) *err = "duplicate hypothesis body hash already exists: " + kv.first;
                return false;
            }
        }
        size_t inter = 0;
        for (const auto & t : qs) if (kv.second.tf.count(t)) inter++;
        const size_t uni = qs.size() + kv.second.tf.size() - inter;
        if (uni > 0 && (double) inter / (double) uni >= 0.70) {
            if (err) *err = "duplicate hypothesis already exists: " + kv.first;
            return false;
        }
    }
    std::string slug = normalize_slug(h.slug.empty() ? h.hypothesis.substr(0, 40) : h.slug);
    if (section_of(slug) != "hypotheses") slug = "hypotheses/" + slug;

    std::ostringstream body;
    body << "# Hypothesis: " << h.hypothesis << "\n\n"
         << "## Inspiration\n";
    for (const auto & ins : h.inspirations) body << "- [[" << normalize_slug(ins) << "]]\n";
    if (h.inspirations.empty()) body << "- (cross-experience synthesis)\n";
    body << "\n## Rationale\n" << (h.rationale.empty() ? "(not specified)" : h.rationale)
         << "\n\n## Falsifiable Condition\n" << h.falsifiable_condition
         << "\n\n## Verification Method\n" << h.verification_method
         << "\n\n## Compute Resources\n" << (h.compute_resources.empty() ? "(TBD)" : h.compute_resources)
         << "\n\n## Expected Improvement\n" << (h.expected_improvement.empty() ? "(TBD)" : h.expected_improvement)
         << "\n\n## Difference From Tried Approaches\n" << (h.diff_from_tried.empty() ? "(novel combination)" : h.diff_from_tried) << "\n";

    BrainNote n;
    n.slug = slug;
    n.section = "hypotheses";
    n.type = "hypothesis";
    n.status = "hypothesis"; // Strictly NEVER promoted to verified automatically
    n.scope = h.project.empty() ? "user" : "project";
    n.project = h.project;
    n.hardware = h.hardware;
    n.model = h.model;
    n.content = body.str();
    n.sources.push_back({"dream", 0, "ai_guess"});
    return write_note_locked(std::move(n), false, err);
}

bool BrainVault::delete_note(const std::string & raw_slug, std::string * err) {
    std::lock_guard<std::mutex> lk(mu_);
    if (frozen_) { if (err) *err = "brain vault is frozen"; return false; }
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
    remove_doc_locked(slug);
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
    if (slug == "index") {
        std::string content;
        if (!read_file_raw(dir_ + "/index.md", &content)) return false;
        if (out) {
            out->slug = "index";
            out->title = "Brain";
            out->content = content;
            out->links = extract_wikilinks(content);
            out->lines = count_lines(content);
        }
        return true;
    }
    auto it = docs_.find(slug);
    if (it == docs_.end()) {
        std::string raw;
        if (!read_file_raw(path_for(slug), &raw)) return false;
        BrainNote n;
        n.slug = slug;
        n.section = section_of(slug);
        n.type = type_from_section(n.section);
        std::string body;
        parse_frontmatter(raw, &n, &body);
        n.content = std::move(body);
        n.title = extract_title(n.content, slug);
        n.links = extract_wikilinks(n.content);
        n.lines = count_lines(n.content);
        index_doc_locked(n);
        it = docs_.find(slug);
    }
    if (out) *out = it->second.note;
    if (record_read && cfg_.telemetry && !frozen_) {
        auto & m = meta_[slug];
        m.reads++;
        m.last_read_ms = now_ms();
        it->second.note.last_used_at_ms = m.last_read_ms;
        if (!session_id.empty() && m.source_session != session_id) m.sessions_used++;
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

// Fixed cacheable prefix (KV snapshot friendly): pinned notes + principles index + stable preferences ONLY.
std::string BrainVault::read_stable_prefix(size_t max_chars) const {
    std::lock_guard<std::mutex> lk(mu_);
    std::ostringstream out;
    std::string pidx;
    if (read_file_raw(dir_ + "/principles.md", &pidx) && !pidx.empty()) {
        out << pidx << "\n";
    }
    std::vector<std::string> stable_slugs;
    for (const auto & kv : docs_) {
        const auto & n = kv.second.note;
        if (n.disabled || n.status == "archived" || n.status == "obsolete") continue;
        if (n.pinned || n.section == "preferences") stable_slugs.push_back(kv.first);
    }
    std::sort(stable_slugs.begin(), stable_slugs.end());
    if (!stable_slugs.empty()) {
        out << "## Pinned & Preferences\n";
        for (const auto & s : stable_slugs) out << "- [[" << s << "]] (" << docs_.at(s).note.title << ")\n";
    }
    std::string res = out.str();
    if (res.size() > max_chars) res = res.substr(0, max_chars) + "\n[...]\n";
    return res;
}

// Compact O(categories) dynamic delta placed AFTER the parked prefix boundary (scales to 10,000+ notes!).
std::string BrainVault::read_dynamic_index(const std::string & project, size_t max_chars) const {
    std::lock_guard<std::mutex> lk(mu_);
    std::map<std::string, int> counts;
    std::vector<std::string> proj_slugs;
    for (const auto & kv : docs_) {
        const auto & n = kv.second.note;
        if (n.disabled || n.status == "archived" || n.status == "obsolete") continue;
        counts[n.section.empty() ? "other" : n.section]++;
        if (!project.empty() && lower_ascii(n.project) == lower_ascii(project)) proj_slugs.push_back(kv.first);
    }
    std::ostringstream out;
    out << "Vault categories (" << docs_.size() << " total): ";
    bool first = true;
    for (const auto & kv : counts) {
        if (!first) out << ", ";
        first = false;
        out << kv.first << "(" << kv.second << ")";
    }
    out << "\n";
    if (!proj_slugs.empty()) {
        std::sort(proj_slugs.begin(), proj_slugs.end());
        out << "Project [" << project << "] notes (up to 15): ";
        for (size_t i = 0; i < proj_slugs.size() && i < 15; ++i) {
            if (i) out << ", ";
            out << "[[" << proj_slugs[i] << "]]";
        }
        out << "\n";
    }
    std::string res = out.str();
    if (res.size() > max_chars) res = res.substr(0, max_chars) + "\n[...]\n";
    return res;
}

std::vector<BrainNote> BrainVault::list_notes(const std::string & section, bool include_archived) const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<BrainNote> out;
    for (const auto & kv : docs_) {
        const auto & n = kv.second.note;
        if (!section.empty() && n.section != section) continue;
        if (!include_archived && (n.section == "archive" || n.status == "archived")) continue;
        out.push_back(n);
    }
    std::sort(out.begin(), out.end(), [](const BrainNote & a, const BrainNote & b) { return a.slug < b.slug; });
    return out;
}

bool BrainVault::rebuild_index() {
    std::lock_guard<std::mutex> lk(mu_);
    if (frozen_) return false;
    return rebuild_index_locked();
}

std::vector<std::pair<std::string, std::string>> BrainVault::list_conflicts() const {
    std::lock_guard<std::mutex> lk(mu_);
    std::set<std::pair<std::string, std::string>> seen;
    std::vector<std::pair<std::string, std::string>> out;
    for (const auto & kv : docs_) {
        const auto & n = kv.second.note;
        for (const auto & c : n.contradicts) {
            auto p = n.slug < c ? std::make_pair(n.slug, c) : std::make_pair(c, n.slug);
            if (seen.insert(p).second) out.push_back(p);
        }
    }
    return out;
}

std::string BrainVault::note_evidence(const std::string & raw_slug) const {
    std::lock_guard<std::mutex> lk(mu_);
    std::string slug;
    if (!resolve_slug_locked(raw_slug, &slug) || !docs_.count(slug)) return "error: no such note";
    const auto & n = docs_.at(slug).note;
    std::ostringstream out;
    out << "Note: [[" << n.slug << "]] (id=" << n.id << ", status=" << n.status
        << ", scope=" << n.scope << ", evidence_count=" << n.evidence_count
        << ", success=" << n.success_count << ", failure=" << n.failure_count << ")\n";
    if (!n.hardware.empty() || !n.model.empty() || !n.project.empty()) {
        out << "Context: project=" << n.project << " hardware=" << n.hardware << " model=" << n.model << "\n";
    }
    out << "Sources:\n";
    if (n.sources.empty()) out << "  (none)\n";
    for (const auto & s : n.sources) {
        out << "  - session_id=" << s.session_id << " event_id=" << s.event_id << " kind=" << s.kind << "\n";
    }
    if (!n.contradicts.empty()) out << "Contradicts: " << format_yaml_inline_list(n.contradicts) << "\n";
    if (!n.supersedes.empty()) out << "Supersedes: " << format_yaml_inline_list(n.supersedes) << "\n";
    return out.str();
}

std::string BrainVault::note_history(const std::string & raw_slug) const {
    std::lock_guard<std::mutex> lk(mu_);
    std::string slug;
    if (!resolve_slug_locked(raw_slug, &slug) || !docs_.count(slug)) return "error: no such note";
    const auto & n = docs_.at(slug).note;
    std::ostringstream out;
    out << "History of [[" << n.slug << "]] (id=" << n.id << "):\n"
        << "  created_at_ms=" << n.created_at_ms << " updated_at_ms=" << n.updated_at_ms
        << " last_verified_at_ms=" << n.last_verified_at_ms << " last_used_at_ms=" << n.last_used_at_ms << "\n"
        << "  status=" << n.status << " pinned=" << (n.pinned ? "true" : "false")
        << " disabled=" << (n.disabled ? "true" : "false") << "\n";
    if (!n.supersedes.empty()) out << "  supersedes=" << format_yaml_inline_list(n.supersedes) << "\n";
    return out.str();
}

// ---- Fast In-Memory Lexical BM25 + 1-Hop Wikilink + Hardware/Status/Telemetry Search ---------------------------

std::vector<BrainHit> BrainVault::search(const std::string & query, int k, const std::string & section) const {
    BrainSearchFilter f;
    f.section = section;
    return search_filtered(query, k, f);
}

std::vector<BrainHit> BrainVault::search_filtered(const std::string & query, int k, const BrainSearchFilter & filter) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (docs_.empty() || k <= 0) return {};

    auto qterms = MemoryStore::terms(query);
    std::sort(qterms.begin(), qterms.end());
    qterms.erase(std::unique(qterms.begin(), qterms.end()), qterms.end());
    if (qterms.empty()) return {};

    const double N = (double) docs_.size();
    const double avg_len = std::max(1.0, (double) total_doc_terms_ / N);
    const std::string hw_cue = filter.hardware.empty() ? detect_hardware_cue(query) : lower_ascii(filter.hardware);

    // 1) Inverted-index BM25 (touches ONLY candidate docs containing at least one query term -> <5ms at 10,000+ notes!)
    std::unordered_map<std::string, double> scores;
    for (const auto & qt : qterms) {
        auto it = inv_.find(qt);
        if (it == inv_.end()) continue;
        const double df = (double) it->second.size();
        const double idf = std::log(1.0 + (N - df + 0.5) / (df + 0.5));
        for (const auto & slug : it->second) {
            if (slug == "principles" || slug == "plans/index") continue;
            const auto & cd = docs_.at(slug);
            const auto & n = cd.note;
            if (!filter.section.empty() && n.section != filter.section) continue;
            if (!filter.project.empty() && !n.project.empty() && lower_ascii(n.project) != lower_ascii(filter.project)) continue;
            if (!filter.hardware.empty() && !n.hardware.empty() && lower_ascii(n.hardware).find(lower_ascii(filter.hardware)) == std::string::npos) continue;
            if (!filter.model.empty() && !n.model.empty() && lower_ascii(n.model).find(lower_ascii(filter.model)) == std::string::npos) continue;
            if (!filter.scope.empty() && n.scope != filter.scope) continue;
            if (!filter.status.empty() && n.status != filter.status) continue;
            if (!filter.include_archived && (n.section == "archive" || n.status == "archived")) continue;
            if (!filter.include_disabled && n.disabled) continue;
            if (!filter.include_obsolete && n.status == "obsolete") continue;

            auto tfit = cd.tf.find(qt);
            if (tfit == cd.tf.end()) continue;
            const double tf = (double) tfit->second;
            scores[slug] += idf * (tf * 2.2) / (tf + 1.2 * (0.25 + 0.75 * (double) cd.doc_len / avg_len));
        }
    }

    // 2) 1-hop [[wikilink]] neighbor boost
    std::unordered_map<std::string, double> boosted = scores;
    for (const auto & kv : scores) {
        const auto & n = docs_.at(kv.first).note;
        for (const auto & lnk : n.links) {
            auto dit = docs_.find(lnk);
            if (dit == docs_.end() || lnk == kv.first) continue;
            const auto & nb = dit->second.note;
            if (!filter.section.empty() && nb.section != filter.section) continue;
            if (!filter.include_archived && (nb.section == "archive" || nb.status == "archived")) continue;
            if (!filter.include_disabled && nb.disabled) continue;
            if (!filter.include_obsolete && nb.status == "obsolete") continue;
            boosted[lnk] += 0.15 * kv.second;
        }
    }

    // 3) Status, hardware affinity, and outcome-linked telemetry weighting
    std::vector<BrainHit> hits;
    hits.reserve(boosted.size());
    for (const auto & kv : boosted) {
        const auto & n = docs_.at(kv.first).note;
        double sc = kv.second;
        // Status weighting: verified > observed > hypothesis > disputed
        if (n.status == "verified") sc *= 1.20;
        else if (n.status == "hypothesis") sc *= 0.85;
        else if (n.status == "disputed") sc *= 0.60;
        // Hardware isolation penalty: if query specifies GPU X and note is explicitly tagged GPU Y (!= X), heavily penalize
        if (!hw_cue.empty() && !n.hardware.empty()) {
            const std::string nhw = lower_ascii(n.hardware);
            if (nhw.find(hw_cue) != std::string::npos) sc *= 1.35;
            else sc *= 0.25;
        }
        uint64_t reads = 0, ver = (uint64_t) n.success_count, fail = (uint64_t) n.failure_count;
        auto mit = meta_.find(kv.first);
        if (mit != meta_.end()) {
            reads = mit->second.reads;
            ver = std::max(ver, mit->second.verified_outcomes);
            fail = std::max(fail, mit->second.failed_outcomes);
        }
        if (cfg_.telemetry) {
            double mult = 1.0 + 0.12 * std::log1p((double) ver) - 0.08 * std::log1p((double) fail);
            mult = std::max(0.75, std::min(1.60, mult));
            sc *= mult;
        }
        if (n.pinned) sc *= 1.10;

        // Build snippet
        const std::string low = lower_ascii(n.content);
        size_t at = std::string::npos;
        for (const auto & qt : qterms) {
            const size_t f = low.find(qt);
            if (f != std::string::npos && f < at) at = f;
        }
        if (at == std::string::npos) at = 0;
        const size_t b = at > 60 ? at - 60 : 0;
        std::string snip = n.content.substr(b, 200);
        for (char & c : snip) if (c == '\n') c = ' ';
        hits.push_back({n.slug, n.title,
                        (b ? "..." : "") + trim_str(snip) + (b + 200 < n.content.size() ? "..." : ""),
                        sc, reads, ver, fail, n.status, n.hardware, n.project, n.scope});
    }
    std::sort(hits.begin(), hits.end(), [](const BrainHit & a, const BrainHit & b) {
        return a.score != b.score ? a.score > b.score : a.slug < b.slug;
    });
    if ((int) hits.size() > k) hits.resize((size_t) k);
    return hits;
}

ValueScore BrainVault::evaluate_note_value(const std::string & raw_slug) const {
    std::lock_guard<std::mutex> lk(mu_);
    ValueScore vs;
    std::string slug;
    if (!resolve_slug_locked(raw_slug, &slug) || !docs_.count(slug)) return vs;
    const auto & n = docs_.at(slug).note;
    auto mit = meta_.find(slug);
    const uint64_t reads = mit != meta_.end() ? mit->second.reads : 0;
    const uint64_t ver = std::max<uint64_t>((uint64_t) n.success_count, mit != meta_.end() ? mit->second.verified_outcomes : 0);
    const uint64_t fail = std::max<uint64_t>((uint64_t) n.failure_count, mit != meta_.end() ? mit->second.failed_outcomes : 0);

    vs.high_signal = (n.section == "failures" || n.section == "rules" || n.section == "principles") ? 0.9 : 0.6;
    vs.high_frequency = std::min(1.0, std::log1p((double) reads) / 3.0);
    vs.high_impact = (n.pinned || n.section == "rules" || n.section == "decisions") ? 0.9 : 0.5;
    vs.novelty = n.contradicts.empty() ? 0.8 : 0.4;
    vs.reliability = n.status == "verified" ? 1.0 : (n.status == "observed" ? 0.65 : (n.status == "hypothesis" ? 0.35 : 0.1));
    if (ver + fail > 0) vs.reliability = 0.5 * vs.reliability + 0.5 * ((double) ver / (double) (ver + fail));
    vs.generality = (n.scope == "shared" || n.section == "principles") ? 1.0 : (n.scope == "user" ? 0.7 : 0.4);
    vs.total = (vs.high_signal + vs.high_frequency + vs.high_impact + vs.novelty + vs.reliability + vs.generality) / 6.0;
    return vs;
}

std::string BrainVault::snapshot(const std::string & section) const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<std::string> slugs;
    for (const auto & kv : docs_) {
        if (!section.empty() && kv.second.note.section != section) continue;
        slugs.push_back(kv.first);
    }
    std::sort(slugs.begin(), slugs.end());
    std::ostringstream out;
    for (const auto & s : slugs) {
        const auto & n = docs_.at(s).note;
        out << "=== " << n.slug << ".md [status=" << n.status << ", scope=" << n.scope << "] ===\n" << n.content;
        if (!n.content.empty() && n.content.back() != '\n') out << "\n";
        out << "\n";
    }
    return out.str();
}

// ---- Stage 1 Zero-Token Deterministic Auditor (meditate) --------------------------------------------------------

BrainAuditReport BrainVault::audit(const std::string & workspace_dir, int min_sessions_for_stale) const {
    std::lock_guard<std::mutex> lk(mu_);
    BrainAuditReport rep;

    // Scan disk directly as well so external orphans are caught
    std::vector<BrainNote> notes;
    std::error_code ec;
    const fs::path root(dir_);
    for (const auto & ent : fs::recursive_directory_iterator(root, ec)) {
        if (!ent.is_regular_file(ec)) continue;
        const fs::path p = ent.path();
        if (p.extension() != ".md") continue;
        const std::string fname = p.filename().string();
        if (!fname.empty() && fname[0] == '.') continue;
        std::string slug = fs::relative(p, root, ec).generic_string();
        if (slug.size() > 3 && slug.compare(slug.size() - 3, 3, ".md") == 0) slug.resize(slug.size() - 3);
        if (slug == "index") continue;
        auto it = docs_.find(slug);
        if (it != docs_.end()) {
            notes.push_back(it->second.note);
        } else {
            std::string raw;
            if (read_file_raw(p.string(), &raw)) {
                BrainNote n;
                n.slug = slug;
                n.section = section_of(slug);
                std::string body;
                parse_frontmatter(raw, &n, &body);
                n.content = std::move(body);
                n.title = extract_title(n.content, slug);
                n.links = extract_wikilinks(n.content);
                n.lines = count_lines(n.content);
                notes.push_back(std::move(n));
            }
        }
    }
    std::sort(notes.begin(), notes.end(), [](const BrainNote & a, const BrainNote & b) { return a.slug < b.slug; });
    rep.total_notes = (int) notes.size();

    std::set<std::string> referenced;
    std::string idx_text;
    if (read_file_raw(dir_ + "/index.md", &idx_text)) {
        for (const auto & l : extract_wikilinks(idx_text)) referenced.insert(l);
    }
    for (const auto & n : notes) {
        for (const auto & l : n.links) referenced.insert(l);
    }
    const bool hierarchical = (int) notes.size() > cfg_.hierarchical_threshold;

    std::vector<std::set<std::string>> term_sets(notes.size());
    for (size_t i = 0; i < notes.size(); ++i) {
        const auto & n = notes[i];
        const auto ts = MemoryStore::terms(n.content);
        term_sets[i].insert(ts.begin(), ts.end());

        if (!hierarchical && !referenced.count(n.slug)) {
            rep.orphaned++;
            rep.items.push_back({n.slug, "orphaned", "not linked from index.md or any other brain note", "index"});
        }
        for (const auto & l : n.links) {
            std::string resolved;
            if (!resolve_slug_locked(l, &resolved)) {
                rep.broken_links++;
                rep.items.push_back({n.slug, "broken_link", "wikilink [[" + l + "]] target does not exist", "fix_link"});
            }
        }
        if (n.slug != "principles" && n.slug != "plans/index" && n.lines > cfg_.max_note_lines) {
            rep.verbose++;
            rep.items.push_back({n.slug, "verbose",
                                 std::to_string(n.lines) + " lines exceeds quality bar (" + std::to_string(cfg_.max_note_lines) + ")",
                                 "condense"});
        }
        if (!n.contradicts.empty() || n.status == "disputed") {
            rep.contradictions++;
            rep.items.push_back({n.slug, "contradiction",
                                 "disputed/contradicts " + format_yaml_inline_list(n.contradicts),
                                 "resolve_conflict"});
        }
        if (n.section != "principles" && n.section != "archive" && n.slug != "principles" && n.slug != "plans/index") {
            auto mit = meta_.find(n.slug);
            const uint64_t reads = mit != meta_.end() ? mit->second.reads : 0;
            const uint64_t ver = std::max<uint64_t>((uint64_t) n.success_count, mit != meta_.end() ? mit->second.verified_outcomes : 0);
            const uint64_t fail = std::max<uint64_t>((uint64_t) n.failure_count, mit != meta_.end() ? mit->second.failed_outcomes : 0);
            if (fail >= 3 && ver == 0) {
                rep.stale++;
                rep.items.push_back({n.slug, "stale",
                                     "associated with " + std::to_string(fail) + " failed outcomes and 0 verified outcomes",
                                     "archive"});
            } else if ((int) total_sessions_observed_ >= min_sessions_for_stale && reads == 0) {
                rep.stale++;
                rep.items.push_back({n.slug, "stale",
                                     "0 reads across " + std::to_string(total_sessions_observed_) + " observed sessions",
                                     "archive"});
            }
        }
        if (!workspace_dir.empty() && (n.section == "codebase" || n.section == "knowledge")) {
            size_t pos = 0;
            while ((pos = n.content.find('`', pos)) != std::string::npos) {
                const size_t end = n.content.find('`', pos + 1);
                if (end == std::string::npos) break;
                const std::string token = n.content.substr(pos + 1, end - pos - 1);
                pos = end + 1;
                if (token.find(' ') == std::string::npos &&
                    (token.rfind("src/", 0) == 0 || token.rfind("include/", 0) == 0 || token.rfind("scripts/", 0) == 0 || token.rfind("tests/", 0) == 0) &&
                    token.find('*') == std::string::npos) {
                    std::error_code pec;
                    if (!fs::exists(fs::path(workspace_dir) / token, pec)) {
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

    // Pairwise redundancy check (capped to <=500 active notes to remain fast at 10K scale)
    const size_t pair_cap = std::min<size_t>(notes.size(), 500);
    for (size_t i = 0; i < pair_cap; ++i) {
        if (notes[i].slug == "principles" || notes[i].slug == "plans/index" || notes[i].section == "archive" || term_sets[i].size() < 8) continue;
        for (size_t j = i + 1; j < pair_cap; ++j) {
            if (notes[j].slug == "principles" || notes[j].slug == "plans/index" || notes[j].section == "archive" || term_sets[j].size() < 8) continue;
            size_t inter = 0;
            for (const auto & t : term_sets[i]) if (term_sets[j].count(t)) inter++;
            const size_t uni = term_sets[i].size() + term_sets[j].size() - inter;
            const double jaccard = uni > 0 ? (double) inter / (double) uni : 0.0;
            if (jaccard >= 0.65) {
                rep.redundant++;
                char buf[120];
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
        << stale << " stale, " << missing_paths << " missing_paths, "
        << contradictions << " contradictions)\n"
        << "- Early-exit gate: " << (early_exit ? "TRIGGERED (skip LLM review)" : "OPEN (eligible for LLM review)") << "\n";
    for (const auto & it : items) {
        out << "- [" << it.category << "] [[" << it.slug << "]]: " << it.reason << " -> " << it.action << "\n";
    }
    return out.str();
}

// ---- Native Cross-Session Historical Miner (ruminate) -----------------------------------------------------------

RuminateReport BrainVault::ruminate_scan(const std::string & data_dir, const ExperienceStore * exp,
                                         int min_freq, const EpisodicLog * episodic) const {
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

    // 1. Scan data_dir/*/memory/segments.log & session.json
    std::error_code ec;
    if (!data_dir.empty() && fs::exists(data_dir, ec)) {
        for (const auto & ent : fs::directory_iterator(data_dir, ec)) {
            if (!ent.is_directory(ec)) continue;
            const std::string sid = ent.path().filename().string();
            if (sid == "ledger" || sid == "brain" || sid == "experience" || sid == "users" || sid == "shared" || sid[0] == '.') continue;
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
                        if (seg.kind == Kind::Error) record("error", seg.text, sid);
                        else if (seg.kind == Kind::TestResult &&
                                 (seg.text.find("FAIL") != std::string::npos || seg.text.find("exit 1") != std::string::npos ||
                                  seg.text.find("error") != std::string::npos)) record("tool_failure", seg.text, sid);
                        else if (seg.kind == Kind::User && looks_like_correction(seg.text)) record("correction", seg.text, sid);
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

    // 2. Scan L2 EpisodicLog (excludes origin=="background" to prevent infinite self-ingestion!)
    if (episodic) {
        const auto evs = episodic->scan_since(0, 5000, "", true);
        std::set<std::string> ep_sess;
        for (const auto & ev : evs) {
            if (!ev.session_id.empty()) ep_sess.insert(ev.session_id);
            if (ev.kind == "error") record("error", ev.text, ev.session_id);
            else if (ev.kind == "correction") record("correction", ev.text, ev.session_id);
            else if (ev.kind == "tool_result" && ev.outcome == "failed") record("tool_failure", ev.text, ev.session_id);
            else if (ev.kind == "experiment" || ev.kind == "decision") record("lesson", ev.text, ev.session_id);
        }
        rep.sessions_scanned += (int) ep_sess.size();
    }

    // 3. Scan ExperienceStore
    if (exp) {
        for (const auto & e : exp->all()) {
            rep.experiences_scanned++;
            const std::string sid = "exp#" + std::to_string(e.id);
            for (const auto & err : e.errors) record("error", err, sid);
            for (const auto & f : e.steps_failed) record("tool_failure", f, sid);
            if (!e.lesson.empty()) record("lesson", e.lesson, sid);
        }
    }

    // 4. Filter by frequency & deduplicate against existing BrainVault notes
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
                if (shared >= 2 && !ps.empty() && (double) shared / (double) ps.size() >= 0.40) known = true;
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

// ---- Outcome Telemetry & 6-Way Reflection Routing --------------------------------------------------------------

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
        if (outcome == "verified") {
            m.verified_outcomes++;
            if (docs_.count(slug)) docs_[slug].note.success_count++;
        } else if (outcome == "failed") {
            m.failed_outcomes++;
            if (docs_.count(slug)) docs_[slug].note.failure_count++;
        }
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

        auto field = [&](const char * name, const std::vector<const char *> & stops) -> std::string {
            const size_t a = block.find(name);
            if (a == std::string::npos) return {};
            size_t b = std::string::npos;
            for (const char * st : stops) {
                const size_t f = block.find(st, a + std::strlen(name));
                if (f != std::string::npos && f < b) b = f;
            }
            return trim_str(block.substr(a + std::strlen(name), b == std::string::npos ? std::string::npos : b - (a + std::strlen(name))));
        };
        std::string route = field("ROUTE:", {"SLUG:", "HARDWARE:", "PROJECT:", "CONTENT:"});
        for (char & c : route) c = (char) std::toupper((unsigned char) c);
        if (route == "DISCARD") continue;
        std::string slug = normalize_slug(field("SLUG:", {"HARDWARE:", "PROJECT:", "MODEL:", "CONTENT:"}));
        std::string hw = field("HARDWARE:", {"PROJECT:", "MODEL:", "CONTENT:"});
        std::string proj = field("PROJECT:", {"HARDWARE:", "MODEL:", "CONTENT:"});
        std::string mod = field("MODEL:", {"HARDWARE:", "PROJECT:", "CONTENT:"});
        std::string content = field("CONTENT:", {});
        if (route.empty() || slug.empty() || content.empty()) continue;

        if (route == "PRINCIPLE" && section_of(slug) != "principles") slug = "principles/" + slug;
        else if ((route == "RULE" || route == "STRUCTURAL") && section_of(slug) != "rules") slug = "rules/" + slug;
        else if ((route == "BACKLOG" || route == "OPEN_ISSUE") && section_of(slug) != "backlog") slug = "backlog/" + slug;
        else if ((route == "BRAIN" || route == "NEW" || route == "UPDATE") && section_of(slug).empty()) slug = "codebase/" + slug;

        if (route == "SKILL_CANDIDATE" || valid_slug(slug)) {
            out.push_back({route, slug, content, hw, proj, mod, "observed"});
        }
    }
    return out;
}

std::vector<std::string> BrainVault::apply_reflection(const std::vector<ReflectionAction> & actions,
                                                      const std::string & source_session,
                                                      std::vector<ReflectionAction> * skill_candidates_out) {
    std::vector<std::string> written;
    for (const auto & act : actions) {
        if (act.route == "DISCARD") continue;
        if (act.route == "SKILL_CANDIDATE") {
            if (skill_candidates_out) skill_candidates_out->push_back(act);
            continue;
        }
        BrainNote n;
        n.slug = act.slug;
        n.content = act.content;
        n.hardware = act.hardware;
        n.project = act.project;
        n.model = act.model;
        n.status = act.status.empty() ? "observed" : act.status;
        if (!source_session.empty()) n.sources.push_back({source_session, 0, "observation"});
        if (write_note_structured(std::move(n), false)) {
            written.push_back(act.slug);
        }
    }
    return written;
}

// ---- Freeze, Digest & Stats ------------------------------------------------------------------------------------

std::string BrainVault::digest_locked() const {
    std::vector<std::string> slugs;
    slugs.reserve(docs_.size());
    for (const auto & kv : docs_) slugs.push_back(kv.first);
    std::sort(slugs.begin(), slugs.end());
    uint64_t a = 1469598103934665603ull, b = 0x9e3779b97f4a7c15ull;
    for (const auto & s : slugs) {
        const auto & n = docs_.at(s).note;
        a = fnv64(n.slug + "\n" + n.content, a);
        b = fnv64(n.content, b ^ a);
    }
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%zu-%016llx%016llx", slugs.size(), (unsigned long long) a, (unsigned long long) b);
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
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%016llx", (unsigned long long) fnv64(idx, 1469598103934665603ull));
    return buf;
}

std::string BrainVault::stable_prefix_digest() const {
    const std::string p = read_stable_prefix();
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%016llx", (unsigned long long) fnv64(p, 1469598103934665603ull));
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
    st.notes = docs_.size();
    for (const auto & kv : docs_) {
        const auto & n = kv.second.note;
        if (n.section == "principles") st.principles++;
        else if (n.section == "codebase") st.codebase++;
        else if (n.section == "knowledge") st.knowledge++;
        else if (n.section == "experiments") st.experiments++;
        else if (n.section == "failures") st.failures++;
        else if (n.section == "decisions") st.decisions++;
        else if (n.section == "hypotheses") st.hypotheses++;
        else if (n.section == "hardware") st.hardware++;
        else if (n.section == "preferences") st.preferences++;
        else if (n.section == "projects") st.projects++;
        else if (n.section == "rules") st.rules++;
        else if (n.section == "plans") st.plans++;
        else if (n.section == "backlog") st.backlog++;
        else if (n.section == "archive") st.archive++;
        else st.other++;
        if (n.status == "verified") st.verified_notes++;
        if (n.status == "disputed" || !n.contradicts.empty()) st.disputed_notes++;
        if (n.pinned) st.pinned_notes++;
        if (n.disabled) st.disabled_notes++;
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
        out << "[[" << h.slug << "]] (" << h.title << ", status=" << h.status << ", score " << sc;
        if (!h.hardware.empty()) out << ", hw=" << h.hardware;
        if (!h.project.empty()) out << ", proj=" << h.project;
        if (h.reads || h.verified || h.failed) {
            out << ", reads=" << h.reads << ", ok=" << h.verified << ", fail=" << h.failed;
        }
        out << ")\n  " << h.snippet << "\n";
    }
    return out.str();
}

std::string BrainVault::render_note(const BrainNote & n, size_t max_chars) {
    std::string s = "=== [[" + n.slug + "]] (" + std::to_string(n.lines) + " lines, status=" + n.status +
                    ", scope=" + n.scope + ") ===\n" + n.content;
    if (s.size() > max_chars) s = s.substr(0, max_chars) + "\n[... truncated ...]\n";
    return s;
}

}  // namespace housho
