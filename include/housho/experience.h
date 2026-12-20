// Experience memory: what earlier tasks taught, kept as structured records on disk and found by the agent
// through tool calls (word search over the records, then reading one). No embeddings, no vector index, and
// nothing is injected into the model's weights or logits.
//
// A record is built by the runtime from what it observed (file changes, test runs, failed attempts with their
// error text, the commands that verified the result) plus one short lesson written by the model. Whether the
// attempt was right is a separate field that only an external verification may set.
#pragma once

#include <mutex>
#include <string>
#include <vector>

namespace housho {

struct Experience {
    long id = 0;
    // "episode": one attempt at one task, as the runtime observed it.
    // "strategy": what several episodes have in common, written once by the model from their records: when it
    // applies, the principles, a procedure, the pitfalls, how to verify. A strategy names no task and carries no
    // task's code; `derived_from` lists its episodes. For a strategy the fields read: goal = when it applies,
    // lesson = principles, steps_ok = procedure, steps_failed = pitfalls.
    std::string kind = "episode";
    std::vector<long> derived_from;
    std::string source;                  // where it came from (task name of the training set); never shown to the model
    std::string goal;                    // the task as it was given
    std::string structure;               // kind of problem: languages, tools, key terms (derived by the runtime)
    std::string outcome = "unverified";  // verified | failed | unverified
    std::vector<std::string> steps_ok;   // file operations and test runs of the attempt, in order
    std::vector<std::string> steps_failed;   // "what -> error"
    std::vector<std::string> errors;     // error messages met, with what was done next
    std::string verification;            // how the result was checked (commands and their outcome)
    std::string code;                    // reusable code or algorithm (final content of the changed files, bounded)
    std::string lesson;                  // the model's own short account: what worked, what did not and why
    std::string checkpoint;              // where the attempt's archived timeline is (session memory); see docs
    long generated_tokens = 0;
    int turns = 0;
};

struct ExperienceHit { long id; double score; std::string outcome, goal, structure; };

class ExperienceStore {
public:
    explicit ExperienceStore(const std::string & dir);
    long add(Experience e);                                      // appends; returns the id
    bool set_outcome(const std::string & source, long id, const std::string & outcome);   // id 0: all of `source`
    // `kind`: "" for every record, or "episode" / "strategy" to search only those
    std::vector<ExperienceHit> search(const std::string & words, int k, const std::string & exclude_source = "", const std::string & kind = "") const;
    bool get(long id, Experience * out) const;
    size_t size() const;
    std::vector<Experience> all() const;
    // Freezing ends all writing (add and set_outcome refuse) and returns a digest of the store's content. An
    // evaluation run freezes the store first and records the digest: nothing an evaluation does can enter it.
    std::string freeze();
    bool frozen() const;
    std::string digest() const;
    static std::string render(const Experience & e, size_t max_chars);
    static std::string render_hits(const std::vector<ExperienceHit> & hits);

private:
    void save() const;
    std::string path_;
    mutable std::mutex mu_;
    std::vector<Experience> recs_;
    bool frozen_ = false;
};

}  // namespace housho
