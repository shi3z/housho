#include "housho/episodic.h"
#include "housho/memory.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <regex>
#include <set>
#include <sstream>

#include <nlohmann/json.hpp>

namespace housho {

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {

int64_t ep_now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

std::string ep_clean_utf8(const std::string & s) {
    return json(s).dump(-1, ' ', false, json::error_handler_t::replace);
}

bool contains_ci(const std::string & hay, const std::string & needle) {
    if (needle.empty()) return true;
    std::string h = hay, n = needle;
    for (char & c : h) if ((unsigned char) c < 0x80) c = (char) std::tolower((unsigned char) c);
    for (char & c : n) if ((unsigned char) c < 0x80) c = (char) std::tolower((unsigned char) c);
    return h.find(n) != std::string::npos;
}

std::string make_snippet(const std::string & text, const std::string & query = "") {
    size_t at = 0;
    if (!query.empty()) {
        std::string low = text, ql = query;
        for (char & c : low) if ((unsigned char) c < 0x80) c = (char) std::tolower((unsigned char) c);
        for (char & c : ql) if ((unsigned char) c < 0x80) c = (char) std::tolower((unsigned char) c);
        const size_t f = low.find(ql);
        if (f != std::string::npos) at = f > 60 ? f - 60 : 0;
    }
    std::string s = text.substr(at, 220);
    for (char & c : s) if (c == '\n' || c == '\r') c = ' ';
    return (at ? "..." : "") + s + (at + 220 < text.size() ? "..." : "");
}

bool write_small_atomic(const std::string & path, const std::string & text) {
    const std::string tmp = path + ".tmp." + std::to_string((long long) ::getpid());
    const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return false;
    size_t off = 0;
    while (off < text.size()) {
        const ssize_t n = ::write(fd, text.data() + off, text.size() - off);
        if (n <= 0) { ::close(fd); ::unlink(tmp.c_str()); return false; }
        off += (size_t) n;
    }
    ::fsync(fd);
    ::close(fd);
    if (::rename(tmp.c_str(), path.c_str()) != 0) { ::unlink(tmp.c_str()); return false; }
    return true;
}

}  // namespace

std::string EpisodicLog::scrub_secrets(const std::string & raw) {
    std::string s = raw;
    // PEM private key blocks
    static const std::regex re_pem(R"(-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----)");
    s = std::regex_replace(s, re_pem, "[REDACTED_PRIVATE_KEY]");
    // Known token prefixes (cf-mail cfm_/cfp_, OpenAI/Anthropic, GitHub, AWS, Slack, Google)
    static const std::regex re_tokens(
        R"(\b(cf[mp]_[A-Za-z0-9_\-]{8,}|sk-[A-Za-z0-9_\-]{12,}|ghp_[A-Za-z0-9]{16,}|gho_[A-Za-z0-9]{16,}|AKIA[0-9A-Z]{16}|xox[baprs]-[A-Za-z0-9\-]{10,}|AIza[0-9A-Za-z_\-]{20,})\b)");
    s = std::regex_replace(s, re_tokens, "[REDACTED_TOKEN]");
    // Authorization: Bearer <token>
    static const std::regex re_bearer(R"((Bearer\s+)[A-Za-z0-9._\-+/=]{12,})", std::regex::icase);
    s = std::regex_replace(s, re_bearer, "$1[REDACTED_BEARER]");
    // Key-value secret assignments (api_key=..., password=..., secret=..., CFMAIL_KEY=...)
    static const std::regex re_kv(R"(((?:api[_-]?key|secret|password|passwd|token|cfmail_key)\s*[:=]\s*["']?)([^\s"',;\n]{6,}))", std::regex::icase);
    s = std::regex_replace(s, re_kv, "$1[REDACTED_SECRET]");

    // High-entropy unknown-format secret detector (Shannon entropy >= 4.2 bits/char, len >= 28, >= 3 char classes).
    // Skips pure-hex digests (git SHA-1/SHA-256), filesystem paths, and plain URLs without embedded credentials.
    auto is_high_entropy_secret = [](const std::string & tok) -> bool {
        if (tok.size() < 28) return false;
        if (tok.find("://") != std::string::npos || tok.find('/') != std::string::npos) return false;
        bool has_lo = false, has_hi = false, has_dig = false, has_sym = false, all_hex = true;
        int freq[256] = {0};
        for (unsigned char c : tok) {
            freq[c]++;
            if (c >= 'a' && c <= 'z') has_lo = true;
            else if (c >= 'A' && c <= 'Z') has_hi = true;
            else if (c >= '0' && c <= '9') has_dig = true;
            else has_sym = true;
            if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'))) all_hex = false;
        }
        if (all_hex) return false; // git SHA-1 / SHA-256 / content_hash
        const int classes = (int) has_lo + (int) has_hi + (int) has_dig + (int) has_sym;
        if (classes < 3 || !has_dig) return false;
        double h = 0.0;
        const double inv = 1.0 / (double) tok.size();
        for (int i = 0; i < 256; ++i) {
            if (freq[i] > 0) {
                const double p = freq[i] * inv;
                h -= p * std::log2(p);
            }
        }
        return h >= 4.2;
    };
    std::string out;
    out.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        auto is_tok_char = [](unsigned char c) {
            return std::isalnum(c) || c == '_' || c == '-' || c == '+' || c == '/' || c == '=' || c == '.' || c == ':';
        };
        if (!is_tok_char((unsigned char) s[i])) {
            out.push_back(s[i++]);
            continue;
        }
        size_t j = i;
        while (j < s.size() && is_tok_char((unsigned char) s[j])) j++;
        const std::string tok = s.substr(i, j - i);
        if (tok.find("REDACTED_") == std::string::npos && is_high_entropy_secret(tok)) {
            out += "[REDACTED_HIGH_ENTROPY]";
        } else {
            out += tok;
        }
        i = j;
    }
    return out;
}

EpisodicLog::EpisodicLog(const std::string & dir) : dir_(dir), path_(dir + "/episodic.jsonl") {
    fs::create_directories(dir_);
    std::lock_guard<std::mutex> lk(mu_);
    load_index_locked();
}

void EpisodicLog::load_index_locked() {
    index_.clear();
    file_end_ = 0;
    std::ifstream in(path_, std::ios::binary);
    if (!in) return;
    std::string line;
    uint64_t off = 0;
    while (std::getline(in, line)) {
        const uint32_t line_bytes = (uint32_t) (line.size() + 1);
        if (!line.empty()) {
            try {
                const json j = json::parse(line);
                Meta m;
                m.event_id = j.value("event_id", (uint64_t) (index_.size() + 1));
                m.offset = off;
                m.len = (uint32_t) line.size();
                m.timestamp_ms = j.value("timestamp_ms", (int64_t) 0);
                m.user_id = j.value("user_id", std::string("default"));
                m.session_id = j.value("session_id", std::string());
                m.project = j.value("project", std::string());
                m.kind = j.value("kind", std::string());
                m.origin = j.value("origin", std::string("user"));
                m.tool = j.value("tool", std::string());
                m.model = j.value("model", std::string());
                m.hardware = j.value("hardware", std::string());
                index_.push_back(std::move(m));
            } catch (...) {
                // Skip torn tail line safely
            }
        }
        off += line_bytes;
    }
    struct stat sb;
    file_end_ = (::stat(path_.c_str(), &sb) == 0) ? (uint64_t) sb.st_size : off;
}

bool EpisodicLog::read_at_locked(const Meta & m, EpisodicEvent * out) const {
    const int fd = ::open(path_.c_str(), O_RDONLY);
    if (fd < 0) return false;
    std::string buf(m.len, '\0');
    const ssize_t n = ::pread(fd, buf.data(), m.len, (off_t) m.offset);
    ::close(fd);
    if (n != (ssize_t) m.len) return false;
    try {
        const json j = json::parse(buf);
        out->event_id = j.value("event_id", m.event_id);
        out->file_offset = m.offset;
        out->file_len = m.len;
        out->timestamp_ms = j.value("timestamp_ms", m.timestamp_ms);
        out->user_id = j.value("user_id", std::string("default"));
        out->session_id = j.value("session_id", std::string());
        out->project = j.value("project", std::string());
        out->kind = j.value("kind", std::string());
        out->origin = j.value("origin", std::string("user"));
        out->tool = j.value("tool", std::string());
        out->model = j.value("model", std::string());
        out->hardware = j.value("hardware", std::string());
        out->config_summary = j.value("config_summary", std::string());
        out->code_ref = j.value("code_ref", std::string());
        out->outcome = j.value("outcome", std::string());
        out->text = j.value("text", std::string());
        return true;
    } catch (...) {
        return false;
    }
}

uint64_t EpisodicLog::append(EpisodicEvent ev) {
    std::lock_guard<std::mutex> lk(mu_);
    ev.event_id = index_.empty() ? 1 : (index_.back().event_id + 1);
    if (ev.timestamp_ms == 0) ev.timestamp_ms = ep_now_ms();
    if (ev.user_id.empty()) ev.user_id = "default";
    if (ev.origin.empty()) ev.origin = "user";
    ev.text = scrub_secrets(ev.text);
    ev.config_summary = scrub_secrets(ev.config_summary);

    auto s = [](const std::string & x) { return json::parse(ep_clean_utf8(x)); };
    const json j = {
        {"event_id", ev.event_id}, {"timestamp_ms", ev.timestamp_ms}, {"user_id", s(ev.user_id)},
        {"session_id", s(ev.session_id)}, {"project", s(ev.project)}, {"kind", s(ev.kind)},
        {"origin", s(ev.origin)}, {"tool", s(ev.tool)}, {"model", s(ev.model)},
        {"hardware", s(ev.hardware)}, {"config_summary", s(ev.config_summary)},
        {"code_ref", s(ev.code_ref)}, {"outcome", s(ev.outcome)}, {"text", s(ev.text)}
    };
    const std::string line = j.dump();
    const std::string rec = line + "\n";

    const int fd = ::open(path_.c_str(), O_WRONLY | O_CREAT | O_APPEND, 0644);
    if (fd < 0) return 0;
    struct stat sb;
    const uint64_t off = (::fstat(fd, &sb) == 0) ? (uint64_t) sb.st_size : file_end_;
    size_t woff = 0;
    while (woff < rec.size()) {
        const ssize_t n = ::write(fd, rec.data() + woff, rec.size() - woff);
        if (n <= 0) { ::close(fd); return 0; }
        woff += (size_t) n;
    }
    ::close(fd);

    Meta m;
    m.event_id = ev.event_id;
    m.offset = off;
    m.len = (uint32_t) line.size();
    m.timestamp_ms = ev.timestamp_ms;
    m.user_id = ev.user_id;
    m.session_id = ev.session_id;
    m.project = ev.project;
    m.kind = ev.kind;
    m.origin = ev.origin;
    m.tool = ev.tool;
    m.model = ev.model;
    m.hardware = ev.hardware;
    index_.push_back(std::move(m));
    file_end_ = off + rec.size();
    return ev.event_id;
}

bool EpisodicLog::read(uint64_t event_id, EpisodicEvent * out) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (event_id == 0 || event_id > index_.size()) return false;
    return read_at_locked(index_[(size_t) event_id - 1], out);
}

std::vector<EpisodicEvent> EpisodicLog::before(uint64_t event_id, int count, bool same_session) const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<EpisodicEvent> out;
    if (event_id == 0 || event_id > index_.size() || count <= 0) return out;
    const auto & anchor = index_[(size_t) event_id - 1];
    for (size_t i = (size_t) event_id - 1; i > 0 && (int) out.size() < count; --i) {
        const auto & m = index_[i - 1];
        if (m.user_id != anchor.user_id) continue;
        if (same_session && !anchor.session_id.empty() && m.session_id != anchor.session_id) continue;
        EpisodicEvent ev;
        if (read_at_locked(m, &ev)) out.push_back(std::move(ev));
    }
    std::reverse(out.begin(), out.end());
    return out;
}

std::vector<EpisodicEvent> EpisodicLog::after(uint64_t event_id, int count, bool same_session) const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<EpisodicEvent> out;
    if (event_id == 0 || event_id > index_.size() || count <= 0) return out;
    const auto & anchor = index_[(size_t) event_id - 1];
    for (size_t i = (size_t) event_id; i < index_.size() && (int) out.size() < count; ++i) {
        const auto & m = index_[i];
        if (m.user_id != anchor.user_id) continue;
        if (same_session && !anchor.session_id.empty() && m.session_id != anchor.session_id) continue;
        EpisodicEvent ev;
        if (read_at_locked(m, &ev)) out.push_back(std::move(ev));
    }
    return out;
}

std::vector<HistoryHit> EpisodicLog::search(const std::string & query, int k,
                                            const std::string & user_id, bool exclude_background) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (k <= 0 || index_.empty()) return {};
    auto qterms = MemoryStore::terms(query);
    std::sort(qterms.begin(), qterms.end());
    qterms.erase(std::unique(qterms.begin(), qterms.end()), qterms.end());
    if (qterms.empty()) return {};

    std::vector<HistoryHit> hits;
    for (const auto & m : index_) {
        if (!user_id.empty() && m.user_id != user_id) continue;
        if (exclude_background && m.origin == "background") continue;
        EpisodicEvent ev;
        if (!read_at_locked(m, &ev)) continue;
        const auto terms = MemoryStore::terms(ev.project + " " + ev.kind + " " + ev.tool + " " + ev.model + " " + ev.hardware + " " + ev.text);
        if (terms.empty()) continue;
        std::unordered_map<std::string, int> tf;
        for (const auto & t : terms) tf[t]++;
        double sc = 0.0;
        int matched = 0;
        for (const auto & qt : qterms) {
            auto it = tf.find(qt);
            if (it != tf.end()) {
                matched++;
                sc += 1.0 + std::log1p((double) it->second);
            }
        }
        if (matched == 0) continue;
        sc *= (double) matched / (double) qterms.size();
        if (ev.kind == "correction" || ev.kind == "experiment" || ev.kind == "decision") sc *= 1.25;
        hits.push_back({ev.event_id, ev.timestamp_ms, sc, ev.session_id, ev.project, ev.kind, ev.tool,
                        ev.model, ev.hardware, make_snippet(ev.text, qterms[0])});
    }
    std::sort(hits.begin(), hits.end(), [](const HistoryHit & a, const HistoryHit & b) {
        return a.score != b.score ? a.score > b.score : a.event_id > b.event_id;
    });
    if ((int) hits.size() > k) hits.resize((size_t) k);
    return hits;
}

static std::vector<HistoryHit> filter_meta(
    const std::vector<EpisodicEvent> & evs, int k, const std::string & query = "") {
    std::vector<HistoryHit> hits;
    for (auto it = evs.rbegin(); it != evs.rend() && (int) hits.size() < k; ++it) {
        hits.push_back({it->event_id, it->timestamp_ms, 1.0, it->session_id, it->project, it->kind,
                        it->tool, it->model, it->hardware, make_snippet(it->text, query)});
    }
    return hits;
}

std::vector<HistoryHit> EpisodicLog::by_project(const std::string & project, int k, const std::string & user_id) const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<EpisodicEvent> evs;
    for (const auto & m : index_) {
        if (!user_id.empty() && m.user_id != user_id) continue;
        if (!contains_ci(m.project, project)) continue;
        EpisodicEvent ev;
        if (read_at_locked(m, &ev)) evs.push_back(std::move(ev));
    }
    return filter_meta(evs, k);
}

std::vector<HistoryHit> EpisodicLog::by_session(const std::string & session_id, int k, const std::string & user_id) const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<HistoryHit> hits;
    for (const auto & m : index_) {
        if (!user_id.empty() && m.user_id != user_id) continue;
        if (m.session_id != session_id) continue;
        EpisodicEvent ev;
        if (read_at_locked(m, &ev)) {
            hits.push_back({ev.event_id, ev.timestamp_ms, 1.0, ev.session_id, ev.project, ev.kind,
                            ev.tool, ev.model, ev.hardware, make_snippet(ev.text)});
            if ((int) hits.size() >= k) break;
        }
    }
    return hits;
}

std::vector<HistoryHit> EpisodicLog::by_time(int64_t from_ms, int64_t to_ms, int k, const std::string & user_id) const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<EpisodicEvent> evs;
    for (const auto & m : index_) {
        if (!user_id.empty() && m.user_id != user_id) continue;
        if (from_ms > 0 && m.timestamp_ms < from_ms) continue;
        if (to_ms > 0 && m.timestamp_ms > to_ms) continue;
        EpisodicEvent ev;
        if (read_at_locked(m, &ev)) evs.push_back(std::move(ev));
    }
    return filter_meta(evs, k);
}

std::vector<HistoryHit> EpisodicLog::by_error(const std::string & query, int k, const std::string & user_id) const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<EpisodicEvent> evs;
    for (const auto & m : index_) {
        if (!user_id.empty() && m.user_id != user_id) continue;
        if (m.kind != "error" && m.kind != "tool_result" && m.kind != "outcome") continue;
        EpisodicEvent ev;
        if (!read_at_locked(m, &ev)) continue;
        if (m.kind != "error" && !contains_ci(ev.text, "error") && !contains_ci(ev.text, "fail") && ev.outcome != "failed") continue;
        if (!query.empty() && !contains_ci(ev.text, query)) continue;
        evs.push_back(std::move(ev));
    }
    return filter_meta(evs, k, query);
}

std::vector<HistoryHit> EpisodicLog::by_tool(const std::string & tool, int k, const std::string & user_id) const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<EpisodicEvent> evs;
    for (const auto & m : index_) {
        if (!user_id.empty() && m.user_id != user_id) continue;
        if (!contains_ci(m.tool, tool)) continue;
        EpisodicEvent ev;
        if (read_at_locked(m, &ev)) evs.push_back(std::move(ev));
    }
    return filter_meta(evs, k);
}

std::vector<HistoryHit> EpisodicLog::by_model(const std::string & model, int k, const std::string & user_id) const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<EpisodicEvent> evs;
    for (const auto & m : index_) {
        if (!user_id.empty() && m.user_id != user_id) continue;
        if (!contains_ci(m.model, model)) continue;
        EpisodicEvent ev;
        if (read_at_locked(m, &ev)) evs.push_back(std::move(ev));
    }
    return filter_meta(evs, k);
}

std::vector<HistoryHit> EpisodicLog::by_hardware(const std::string & hardware, int k, const std::string & user_id) const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<EpisodicEvent> evs;
    for (const auto & m : index_) {
        if (!user_id.empty() && m.user_id != user_id) continue;
        if (!contains_ci(m.hardware, hardware)) continue;
        EpisodicEvent ev;
        if (read_at_locked(m, &ev)) evs.push_back(std::move(ev));
    }
    return filter_meta(evs, k);
}

uint64_t EpisodicLog::read_cursor(const std::string & consumer) const {
    std::lock_guard<std::mutex> lk(mu_);
    std::ifstream in(dir_ + "/.cursor_" + consumer + ".json");
    if (!in) return 0;
    try {
        json j = json::parse(in);
        return j.value("last_event_id", (uint64_t) 0);
    } catch (...) {
        return 0;
    }
}

bool EpisodicLog::write_cursor(uint64_t last_event_id, const std::string & consumer) const {
    std::lock_guard<std::mutex> lk(mu_);
    const json j = {{"consumer", consumer}, {"last_event_id", last_event_id}, {"updated_ms", ep_now_ms()}};
    return write_small_atomic(dir_ + "/.cursor_" + consumer + ".json", j.dump(1) + "\n");
}

std::vector<EpisodicEvent> EpisodicLog::scan_since(uint64_t after_event_id, int max_events,
                                                   const std::string & user_id, bool exclude_background) const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<EpisodicEvent> out;
    for (const auto & m : index_) {
        if (m.event_id <= after_event_id) continue;
        if (!user_id.empty() && m.user_id != user_id) continue;
        if (exclude_background && m.origin == "background") continue;
        EpisodicEvent ev;
        if (read_at_locked(m, &ev)) out.push_back(std::move(ev));
        if ((int) out.size() >= max_events) break;
    }
    return out;
}

size_t EpisodicLog::size() const {
    std::lock_guard<std::mutex> lk(mu_);
    return index_.size();
}

uint64_t EpisodicLog::bytes_on_disk() const {
    std::lock_guard<std::mutex> lk(mu_);
    return file_end_;
}

std::string EpisodicLog::render_hits(const std::vector<HistoryHit> & hits) {
    if (hits.empty()) return "no matching history events";
    std::ostringstream out;
    for (const auto & h : hits) {
        out << "ev#" << h.event_id << " [" << h.kind;
        if (!h.project.empty()) out << ", proj=" << h.project;
        if (!h.hardware.empty()) out << ", hw=" << h.hardware;
        if (!h.model.empty()) out << ", model=" << h.model;
        if (!h.tool.empty()) out << ", tool=" << h.tool;
        out << ", sess=" << h.session_id << "]\n  " << h.snippet << "\n";
    }
    return out.str();
}

std::string EpisodicLog::render_event(const EpisodicEvent & ev, size_t max_chars) {
    std::ostringstream out;
    out << "=== Event #" << ev.event_id << " [" << ev.kind << "] ===\n"
        << "session: " << ev.session_id << " | project: " << ev.project
        << " | hardware: " << ev.hardware << " | model: " << ev.model
        << " | tool: " << ev.tool << " | outcome: " << ev.outcome << "\n";
    if (!ev.code_ref.empty()) out << "code_ref: " << ev.code_ref << "\n";
    out << "\n" << ev.text << "\n";
    std::string s = out.str();
    if (s.size() > max_chars) s = s.substr(0, max_chars) + "\n[... truncated ...]\n";
    return s;
}

}  // namespace housho
