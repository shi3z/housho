#include "housho/multi_user_memory.h"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <set>

namespace housho {

namespace fs = std::filesystem;

bool MultiUserMemory::valid_user_id(const std::string & uid) {
    if (uid.empty() || uid.size() > 64) return false;
    if (uid.find("..") != std::string::npos || uid.find('/') != std::string::npos || uid.find('\\') != std::string::npos) return false;
    for (unsigned char c : uid) {
        if (!(std::isalnum(c) || c == '-' || c == '_' || c == '.')) return false;
    }
    return true;
}

std::string MultiUserMemory::sanitize_user_id(const std::string & uid) {
    std::string out;
    for (unsigned char c : uid) {
        if (std::isalnum(c) || c == '-' || c == '_') out += (char) std::tolower(c);
    }
    if (out.empty()) out = "default";
    if (out.size() > 64) out.resize(64);
    return out;
}

MultiUserMemory::MultiUserMemory(const std::string & root_dir, BrainConfig base_cfg)
    : root_(root_dir), base_cfg_(base_cfg) {
    fs::create_directories(root_ + "/shared/brain");
    fs::create_directories(root_ + "/shared/skills");
    fs::create_directories(root_ + "/users");
    shared_brain_.reset(new BrainVault(root_ + "/shared/brain", base_cfg_));
    shared_skills_.reset(new SkillStore(root_ + "/shared/skills"));
}

UserMemorySpace & MultiUserMemory::user(const std::string & raw_uid) {
    const std::string uid = valid_user_id(raw_uid) ? raw_uid : sanitize_user_id(raw_uid);
    std::lock_guard<std::mutex> lk(mu_);
    auto it = users_.find(uid);
    if (it != users_.end()) return *it->second;
    const std::string udir = root_ + "/users/" + uid;
    fs::create_directories(udir + "/brain");
    fs::create_directories(udir + "/skills");
    fs::create_directories(udir + "/history");
    auto sp = std::make_unique<UserMemorySpace>();
    sp->user_id = uid;
    BrainConfig ucfg = base_cfg_;
    ucfg.seed_principles = false; // Starter shared principles live in shared_brain_ (no duplication)
    sp->brain.reset(new BrainVault(udir + "/brain", ucfg));
    sp->skills.reset(new SkillStore(udir + "/skills"));
    sp->episodic.reset(new EpisodicLog(udir + "/history"));
    UserMemorySpace & ref = *sp;
    users_[uid] = std::move(sp);
    return ref;
}

std::vector<BrainHit> MultiUserMemory::search_for_user(const std::string & user_id, const std::string & query,
                                                       int k, const BrainSearchFilter & filter,
                                                       bool include_shared) {
    UserMemorySpace & sp = user(user_id);
    std::vector<BrainHit> hits = sp.brain->search_filtered(query, k, filter);
    if (include_shared) {
        BrainSearchFilter sf = filter;
        sf.scope = "shared"; // Only explicitly shared general knowledge may cross users
        auto sh = shared_brain_->search_filtered(query, k, sf);
        std::set<std::string> have;
        for (const auto & h : hits) have.insert(h.slug);
        for (auto & h : sh) {
            if (!have.count(h.slug)) hits.push_back(std::move(h));
        }
    }
    std::sort(hits.begin(), hits.end(), [](const BrainHit & a, const BrainHit & b) {
        return a.score != b.score ? a.score > b.score : a.slug < b.slug;
    });
    if ((int) hits.size() > k) hits.resize((size_t) k);
    return hits;
}

std::vector<std::string> MultiUserMemory::list_users() const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<std::string> out;
    std::error_code ec;
    if (fs::exists(root_ + "/users", ec)) {
        for (const auto & ent : fs::directory_iterator(root_ + "/users", ec)) {
            if (ent.is_directory(ec)) out.push_back(ent.path().filename().string());
        }
    }
    std::sort(out.begin(), out.end());
    return out;
}

}  // namespace housho
