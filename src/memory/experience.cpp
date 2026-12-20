#include "housho/experience.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>

#include <nlohmann/json.hpp>

namespace housho {

using json = nlohmann::json;

static std::string clean_utf8(const std::string & s) { return json(s).dump(-1, ' ', false, json::error_handler_t::replace); }

static json to_json(const Experience & e) {
    auto arr = [](const std::vector<std::string> & v) {
        json a = json::array();
        for (const auto & x : v) a.push_back(json::parse(clean_utf8(x)));
        return a;
    };
    auto str = [](const std::string & x) { return json::parse(clean_utf8(x)); };
    return {{"id", e.id}, {"kind", e.kind}, {"derived_from", e.derived_from}, {"source", str(e.source)}, {"goal", str(e.goal)}, {"structure", str(e.structure)}, {"outcome", e.outcome},
            {"steps_ok", arr(e.steps_ok)}, {"steps_failed", arr(e.steps_failed)}, {"errors", arr(e.errors)}, {"verification", str(e.verification)},
            {"code", str(e.code)}, {"lesson", str(e.lesson)}, {"checkpoint", str(e.checkpoint)}, {"generated_tokens", e.generated_tokens}, {"turns", e.turns}};
}

static Experience from_json(const json & j) {
    Experience e;
    e.id = j.value("id", 0L);
    e.kind = j.value("kind", "episode");
    if (j.contains("derived_from")) e.derived_from = j["derived_from"].get<std::vector<long>>();
    e.source = j.value("source", "");
    e.goal = j.value("goal", "");
    e.structure = j.value("structure", "");
    e.outcome = j.value("outcome", "unverified");
    for (const char * k : {"steps_ok", "steps_failed", "errors"}) {
        std::vector<std::string> & v = std::string(k) == "steps_ok" ? e.steps_ok : std::string(k) == "steps_failed" ? e.steps_failed : e.errors;
        if (j.contains(k)) for (const auto & x : j[k]) v.push_back(x.get<std::string>());
    }
    e.verification = j.value("verification", "");
    e.code = j.value("code", "");
    e.lesson = j.value("lesson", "");
    e.checkpoint = j.value("checkpoint", "");
    e.generated_tokens = j.value("generated_tokens", 0L);
    e.turns = j.value("turns", 0);
    return e;
}

ExperienceStore::ExperienceStore(const std::string & dir) {
    std::filesystem::create_directories(dir);
    path_ = dir + "/experience.jsonl";
    std::ifstream in(path_);
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        try { recs_.push_back(from_json(json::parse(line))); } catch (...) {}
    }
    frozen_ = std::filesystem::exists(dir + "/FROZEN");
}

void ExperienceStore::save() const {
    const std::string tmp = path_ + ".tmp";
    {
        std::ofstream out(tmp, std::ios::trunc);
        for (const auto & e : recs_) out << to_json(e).dump() << "\n";
    }
    std::filesystem::rename(tmp, path_);
}

static uint64_t fnv64(const std::string & s, uint64_t h) {
    for (unsigned char c : s) h = (h ^ c) * 1099511628211ull;
    return h;
}

std::string ExperienceStore::digest() const {
    std::lock_guard<std::mutex> lk(mu_);
    uint64_t a = 1469598103934665603ull, b = 0x9e3779b97f4a7c15ull;
    for (const auto & e : recs_) {
        const std::string line = to_json(e).dump();
        a = fnv64(line, a);
        b = fnv64(line, b ^ a);
    }
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%zu-%016llx%016llx", recs_.size(), (unsigned long long) a, (unsigned long long) b);
    return buf;
}

std::string ExperienceStore::freeze() {
    const std::string d = digest();
    std::lock_guard<std::mutex> lk(mu_);
    frozen_ = true;
    std::ofstream(path_.substr(0, path_.rfind('/')) + "/FROZEN") << d << "\n";
    return d;
}

bool ExperienceStore::frozen() const {
    std::lock_guard<std::mutex> lk(mu_);
    return frozen_;
}

std::vector<Experience> ExperienceStore::all() const {
    std::lock_guard<std::mutex> lk(mu_);
    return recs_;
}

long ExperienceStore::add(Experience e) {
    std::lock_guard<std::mutex> lk(mu_);
    if (frozen_) return 0;
    long mx = 0;
    for (const auto & r : recs_) mx = std::max(mx, r.id);
    e.id = mx + 1;
    recs_.push_back(e);
    save();
    return e.id;
}

bool ExperienceStore::set_outcome(const std::string & source, long id, const std::string & outcome) {
    std::lock_guard<std::mutex> lk(mu_);
    if (frozen_) return false;
    bool any = false;
    for (auto & r : recs_)
        if ((id ? r.id == id : r.source == source)) { r.outcome = outcome; any = true; }
    if (any) save();
    return any;
}

size_t ExperienceStore::size() const {
    std::lock_guard<std::mutex> lk(mu_);
    return recs_.size();
}

bool ExperienceStore::get(long id, Experience * out) const {
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto & r : recs_)
        if (r.id == id) { *out = r; return true; }
    return false;
}

static std::vector<std::string> words_of(const std::string & s) {
    std::vector<std::string> w;
    std::string cur;
    auto flush = [&] {
        if (cur.size() >= 3) w.push_back(cur);
        cur.clear();
    };
    for (unsigned char c : s) {
        if (std::isalnum(c) || c == '_' || c >= 0x80) cur += (char) std::tolower(c);
        else flush();
    }
    flush();
    return w;
}

// Word overlap weighted by how rare a word is among the records. The searcher is the agent: it chooses the words.
std::vector<ExperienceHit> ExperienceStore::search(const std::string & words, int k, const std::string & exclude_source, const std::string & kind) const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<std::set<std::string>> docs;
    std::map<std::string, int> df;
    for (const auto & r : recs_) {
        std::string all = r.goal + " " + r.structure + " " + r.lesson + " " + r.verification;
        for (const auto & x : r.errors) all += " " + x;
        for (const auto & x : r.steps_failed) all += " " + x;
        const auto w = words_of(all);
        docs.emplace_back(w.begin(), w.end());
        for (const auto & x : docs.back()) df[x]++;
    }
    const auto qv = words_of(words);
    const std::set<std::string> q(qv.begin(), qv.end());
    std::vector<ExperienceHit> hits;
    const double n = (double) recs_.size();
    for (size_t i = 0; i < recs_.size(); ++i) {
        if (!exclude_source.empty() && recs_[i].source == exclude_source) continue;
        if (!kind.empty() && recs_[i].kind != kind) continue;
        double s = 0;
        for (const auto & x : q)
            if (docs[i].count(x)) s += std::log(1.0 + n / (double) df[x]);
        if (s <= 0) continue;
        if (recs_[i].kind == "strategy") s *= 1.5;               // a strategy is meant to transfer; an episode is one case
        if (recs_[i].outcome == "verified") s *= 1.25;           // a checked result is worth more than an unchecked one
        hits.push_back({recs_[i].id, s, recs_[i].kind == "strategy" ? std::string("strategy") : recs_[i].outcome, recs_[i].goal.substr(0, 200),
                        recs_[i].structure.substr(0, 160)});
    }
    std::sort(hits.begin(), hits.end(), [](const ExperienceHit & a, const ExperienceHit & b) { return a.score != b.score ? a.score > b.score : a.id < b.id; });
    if ((int) hits.size() > k) hits.resize(k);
    return hits;
}

std::string ExperienceStore::render_hits(const std::vector<ExperienceHit> & hits) {
    if (hits.empty()) return "no matching experience";
    std::string s;
    for (const auto & h : hits) {
        std::string g = h.goal;
        std::replace(g.begin(), g.end(), '\n', ' ');
        s += "#" + std::to_string(h.id) + " [" + h.outcome + "] " + g + "\n    " + h.structure + "\n";
    }
    return s;
}

std::string ExperienceStore::render(const Experience & e, size_t max_chars) {
    auto list = [](const std::vector<std::string> & v, size_t cap) {
        std::string s;
        for (size_t i = v.size() > cap ? v.size() - cap : 0; i < v.size(); ++i) s += "- " + v[i].substr(0, 400) + "\n";
        return s.empty() ? std::string("(none)\n") : s;
    };
    std::string s;
    if (e.kind == "strategy") {
        s = "Strategy #" + std::to_string(e.id) + " (drawn from " + std::to_string(e.derived_from.size()) + " earlier attempts at other tasks; a guide, check it against this task)\n";
        s += "## Applies when\n" + e.goal + "\n## Principles\n" + e.lesson + "\n## Procedure\n" + list(e.steps_ok, 20) + "## Pitfalls\n" + list(e.steps_failed, 12) +
             "## How to verify\n" + (e.verification.empty() ? "(not recorded)" : e.verification) + "\n## Episodes behind it\n";
        for (long id : e.derived_from) s += "#" + std::to_string(id) + " ";
        s += "\n";
    } else {
        s = "Experience #" + std::to_string(e.id) + " (outcome: " + e.outcome + "; an earlier, different task: adapt, do not copy blindly)\n";
        s += "## Goal\n" + e.goal.substr(0, 1200) + "\n## Kind of problem\n" + e.structure + "\n## Lesson\n" + (e.lesson.empty() ? "(none recorded)" : e.lesson) +
             "\n## What was done\n" + list(e.steps_ok, 20) + "## What failed\n" + list(e.steps_failed, 12) + "## Errors met\n" + list(e.errors, 8) +
             "## How it was verified\n" + (e.verification.empty() ? "(not recorded)" : e.verification) + "\n";
        if (!e.code.empty()) s += "## Code\n" + e.code + "\n";
    }
    if (s.size() > max_chars) s = s.substr(0, max_chars) + "\n[... truncated ...]\n";
    return s;
}

}  // namespace housho
