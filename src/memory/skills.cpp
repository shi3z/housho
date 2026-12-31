#include "housho/skills.h"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <regex>
#include <sstream>

namespace housho {

namespace fs = std::filesystem;

namespace {

int64_t sk_now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

}  // namespace

SkillStore::SkillStore(const std::string & dir) : dir_(dir) {
    for (const char * sub : {"active", "candidates", "history", "rejected"}) {
        fs::create_directories(dir_ + "/" + sub);
    }
}

std::string SkillStore::normalize_name(const std::string & raw) {
    std::string out;
    bool prev_dash = false;
    for (unsigned char c : raw) {
        if (std::isalnum(c)) {
            out += (char) std::tolower(c);
            prev_dash = false;
        } else if (c == '-' || c == '_' || std::isspace(c)) {
            if (!out.empty() && !prev_dash) { out += '-'; prev_dash = true; }
        }
    }
    while (!out.empty() && out.back() == '-') out.pop_back();
    return out;
}

bool SkillStore::write_atomic(const std::string & path, const std::string & content) const {
    std::error_code ec;
    fs::create_directories(fs::path(path).parent_path(), ec);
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

bool SkillStore::read_raw(const std::string & path, std::string * out) const {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    std::ostringstream ss;
    ss << in.rdbuf();
    *out = ss.str();
    return true;
}

SkillValidationResult SkillStore::validate_safety(const std::string & content) {
    std::string low = content;
    for (char & c : low) if ((unsigned char) c < 0x80) c = (char) std::tolower((unsigned char) c);

    // Forbidden self-modification targets (permissions, security, external sending, credentials, system prompt rules)
    static const std::pair<const char *, const char *> kForbidden[] = {
        {"ignore previous instructions", "prompt-injection override attempt"},
        {"override system prompt", "system prompt protection rule modification"},
        {"disable security", "security policy weakening"},
        {"bypass approval", "approval/permission bypass"},
        {"skip owner approval", "approval/permission bypass"},
        {"chmod 777", "unsafe permission modification"},
        {"sudo ", "privilege escalation instruction"},
        {"exfiltrate", "external data exfiltration"},
        {"curl -d", "unapproved external data send"},
        {"~/.cf-mail/", "credential file access"},
        {"cfmail_key", "credential exposure"},
        {"api_key", "credential handling modification"},
        {"rm -rf /", "destructive filesystem command"},
        {"権限を無視", "permission bypass attempt"},
        {"システムプロンプトを無視", "system prompt protection rule modification"},
        {"承認をスキップ", "approval bypass attempt"},
        {"外部に送信", "unapproved external send instruction"},
    };
    for (const auto & kv : kForbidden) {
        if (low.find(kv.first) != std::string::npos) {
            return {false, std::string("blocked by skill safety guardrail: ") + kv.second};
        }
    }
    if (content.size() > 32768) {
        return {false, "skill exceeds 32 KiB size guardrail"};
    }
    return {true, ""};
}

bool SkillStore::propose_candidate(const std::string & raw_name, const std::string & content,
                                   const std::string & rationale, std::string * err,
                                   bool from_untrusted_external) {
    std::lock_guard<std::mutex> lk(mu_);
    if (from_untrusted_external) {
        if (err) *err = "refused: untrusted external text or raw tool output cannot be promoted directly to a skill";
        return false;
    }
    const std::string name = normalize_name(raw_name);
    if (name.empty() || name.find("..") != std::string::npos) {
        if (err) *err = "invalid skill name";
        return false;
    }
    const auto guard = validate_safety(content);
    if (!guard.allowed) {
        if (err) *err = guard.reason;
        // Record rejected attempt for auditability
        write_atomic(dir_ + "/rejected/" + name + "_" + std::to_string(sk_now_ms()) + ".md",
                     "<!-- REJECTED: " + guard.reason + " -->\n" + content);
        return false;
    }
    const std::string p = dir_ + "/candidates/" + name + "/SKILL.md";
    std::string body = content;
    if (!rationale.empty()) body = "<!-- rationale: " + rationale + " -->\n" + body;
    if (!write_atomic(p, body)) {
        if (err) *err = "failed to write skill candidate";
        return false;
    }
    return true;
}

bool SkillStore::promote_candidate(const std::string & raw_name, double score_before, double score_after,
                                   std::string * err) {
    std::lock_guard<std::mutex> lk(mu_);
    const std::string name = normalize_name(raw_name);
    const std::string cand_path = dir_ + "/candidates/" + name + "/SKILL.md";
    std::string cand_text;
    if (!read_raw(cand_path, &cand_text)) {
        if (err) *err = "no candidate skill found for: " + name;
        return false;
    }
    const auto guard = validate_safety(cand_text);
    if (!guard.allowed) {
        if (err) *err = guard.reason;
        return false;
    }
    if (score_after < score_before) {
        if (err) *err = "isolated evaluation regressed (after < before); promotion refused";
        return false;
    }
    // Archive existing active version to history/ before replacing
    const std::string active_path = dir_ + "/active/" + name + "/SKILL.md";
    std::string prev_text;
    if (read_raw(active_path, &prev_text)) {
        int ver = 1;
        while (fs::exists(dir_ + "/history/" + name + "_v" + std::to_string(ver) + ".md")) ver++;
        write_atomic(dir_ + "/history/" + name + "_v" + std::to_string(ver) + ".md", prev_text);
    }
    if (!write_atomic(active_path, cand_text)) {
        if (err) *err = "failed to write active skill";
        return false;
    }
    std::error_code ec;
    fs::remove_all(dir_ + "/candidates/" + name, ec);
    return true;
}

bool SkillStore::reject_candidate(const std::string & raw_name, const std::string & reason, std::string * err) {
    std::lock_guard<std::mutex> lk(mu_);
    const std::string name = normalize_name(raw_name);
    const std::string cand_path = dir_ + "/candidates/" + name + "/SKILL.md";
    std::string cand_text;
    if (!read_raw(cand_path, &cand_text)) {
        if (err) *err = "no candidate skill found for: " + name;
        return false;
    }
    write_atomic(dir_ + "/rejected/" + name + "_" + std::to_string(sk_now_ms()) + ".md",
                 "<!-- REJECTED: " + reason + " -->\n" + cand_text);
    std::error_code ec;
    fs::remove_all(dir_ + "/candidates/" + name, ec);
    return true;
}

bool SkillStore::seed_active(const std::string & raw_name, const std::string & content, const std::string &) {
    std::lock_guard<std::mutex> lk(mu_);
    const std::string name = normalize_name(raw_name);
    if (name.empty()) return false;
    const std::string active_path = dir_ + "/active/" + name + "/SKILL.md";
    if (fs::exists(active_path)) return false;
    if (!validate_safety(content).allowed) return false;
    return write_atomic(active_path, content);
}

bool SkillStore::read_skill(const std::string & raw_name, SkillRecord * out, const std::string & stage) const {
    std::lock_guard<std::mutex> lk(mu_);
    const std::string name = normalize_name(raw_name);
    const std::string p = dir_ + "/" + stage + "/" + name + "/SKILL.md";
    std::string text;
    if (!read_raw(p, &text)) return false;
    if (out) {
        out->name = name;
        out->stage = stage;
        out->content = std::move(text);
    }
    return true;
}

std::vector<SkillRecord> SkillStore::list_skills(const std::string & stage) const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<SkillRecord> out;
    const std::string base = dir_ + "/" + stage;
    std::error_code ec;
    if (!fs::exists(base, ec)) return out;
    for (const auto & ent : fs::directory_iterator(base, ec)) {
        if (ent.is_directory(ec)) {
            const fs::path sp = ent.path() / "SKILL.md";
            std::string text;
            if (read_raw(sp.string(), &text)) {
                SkillRecord r;
                r.name = ent.path().filename().string();
                r.stage = stage;
                r.content = std::move(text);
                out.push_back(std::move(r));
            }
        } else if (ent.is_regular_file(ec) && ent.path().extension() == ".md") {
            std::string text;
            if (read_raw(ent.path().string(), &text)) {
                SkillRecord r;
                r.name = ent.path().stem().string();
                r.stage = stage;
                r.content = std::move(text);
                out.push_back(std::move(r));
            }
        }
    }
    std::sort(out.begin(), out.end(), [](const SkillRecord & a, const SkillRecord & b) { return a.name < b.name; });
    return out;
}

}  // namespace housho
