// L4 Procedural Memory (SkillStore): versioned procedural skills with isolated candidate evaluation
// and hard security guardrails against unauthorized self-modification or prompt-injection promotion.
//
// Directory layout:
//   skills/
//     active/<name>/SKILL.md      <- currently active procedures
//     candidates/<name>/SKILL.md  <- proposed improvements awaiting isolated evaluation
//     history/<name>_vN.md        <- immutable version history prior to promotion
//     rejected/<name>_<ts>.md     <- rejected candidates with reason
#pragma once

#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace housho {

struct SkillRecord {
    std::string name;                    // e.g. "gpu-optimization", "benchmarking", "debugging"
    std::string stage;                   // active | candidates | history | rejected
    int version = 1;
    std::string scope = "user";          // user | shared
    std::string content;
    std::string rationale;
    double eval_score_before = 0.0;
    double eval_score_after = 0.0;
    int64_t updated_ms = 0;
};

struct SkillValidationResult {
    bool allowed = true;
    std::string reason;
};

class SkillStore {
public:
    explicit SkillStore(const std::string & dir);

    const std::string & dir() const { return dir_; }

    // Hard security guardrail: blocks any skill text attempting to weaken security, permissions,
    // credentials, external exfiltration/sending, or system-prompt protection rules, or raw untrusted
    // external instruction injection.
    static SkillValidationResult validate_safety(const std::string & content);

    // Non-destructive proposal: always writes to candidates/ first (never overwrites active/ directly).
    bool propose_candidate(const std::string & name, const std::string & content,
                           const std::string & rationale, std::string * err = nullptr,
                           bool from_untrusted_external = false);

    // Promotes a validated candidate into active/ ONLY after isolated evaluation passes (score_after >= score_before).
    // Archives prior active version into history/.
    bool promote_candidate(const std::string & name, double score_before, double score_after,
                           std::string * err = nullptr);

    // Moves a failing/unsafe candidate into rejected/ with reason.
    bool reject_candidate(const std::string & name, const std::string & reason, std::string * err = nullptr);

    // Read an active (or candidate) skill.
    bool read_skill(const std::string & name, SkillRecord * out, const std::string & stage = "active") const;
    std::vector<SkillRecord> list_skills(const std::string & stage = "active") const;

    // Seed an initial active skill (idempotent; guarded by safety validation).
    bool seed_active(const std::string & name, const std::string & content, const std::string & scope = "shared");

private:
    static std::string normalize_name(const std::string & raw);
    bool write_atomic(const std::string & path, const std::string & content) const;
    bool read_raw(const std::string & path, std::string * out) const;

    std::string dir_;
    mutable std::mutex mu_;
};

}  // namespace housho
