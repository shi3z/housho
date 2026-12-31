// Multi-user and 4-scope (session | project | user | shared) memory isolation manager.
// Directory layout:
//   <root>/
//     shared/
//       brain/
//       skills/
//     users/
//       <user_id>/
//         brain/
//         skills/
//         history/
#pragma once

#include "housho/brain.h"
#include "housho/episodic.h"
#include "housho/skills.h"

#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>

namespace housho {

struct UserMemorySpace {
    std::string user_id;
    std::unique_ptr<BrainVault> brain;
    std::unique_ptr<SkillStore> skills;
    std::unique_ptr<EpisodicLog> episodic;
};

class MultiUserMemory {
public:
    explicit MultiUserMemory(const std::string & root_dir, BrainConfig base_cfg = {});

    static bool valid_user_id(const std::string & uid);
    static std::string sanitize_user_id(const std::string & uid);

    // Returns (or creates) an isolated user space; User A and User B never share mutable vaults or logs.
    UserMemorySpace & user(const std::string & user_id);

    // Shared vault contains ONLY explicitly approved scope="shared" general knowledge & verified common skills.
    BrainVault & shared_brain() { return *shared_brain_; }
    SkillStore & shared_skills() { return *shared_skills_; }

    // Cross-scope search for a user: searches ONLY user's own vault + explicitly shared vault (NEVER another user).
    std::vector<BrainHit> search_for_user(const std::string & user_id, const std::string & query,
                                          int k = 6, const BrainSearchFilter & filter = {},
                                          bool include_shared = true);

    std::vector<std::string> list_users() const;

private:
    std::string root_;
    BrainConfig base_cfg_;
    mutable std::mutex mu_;
    std::unique_ptr<BrainVault> shared_brain_;
    std::unique_ptr<SkillStore> shared_skills_;
    std::unordered_map<std::string, std::unique_ptr<UserMemorySpace>> users_;
};

}  // namespace housho
