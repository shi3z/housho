// Experience store: records persist, word search finds them, strategies rank above episodes, a task does not see
// its own record, and a frozen store cannot be written to. No model needed.
#include "housho/experience.h"

#include <cstdio>
#include <cstdlib>
#include <string>

using namespace housho;
static int failed = 0;
static void check(bool ok, const std::string & what) {
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    failed += !ok;
}

int main() {
    char tmpl[] = "/tmp/housho_exp_XXXXXX";
    const std::string dir = mkdtemp(tmpl);
    std::string digest0;
    {
        ExperienceStore st(dir);
        Experience a;
        a.source = "task-a";
        a.goal = "Recover rows from a corrupted sqlite write-ahead log";
        a.structure = "files changed: .py; commands: python3 sqlite3";
        a.errors = {"sqlite3.DatabaseError: database disk image is malformed"};
        a.steps_failed = {"run python3 recover.py -> sqlite3.DatabaseError: database disk image is malformed"};
        a.lesson = "Parse the WAL frames directly; do not open the database with the library.";
        const long ia = st.add(a);
        Experience b;
        b.source = "task-b";
        b.goal = "Speed up a graph isomorphism routine in networkx";
        b.structure = "files changed: .py; commands: pytest";
        b.outcome = "verified";
        const long ib = st.add(b);
        Experience s;
        s.kind = "strategy";
        s.goal = "A binary file format is damaged and the usual library refuses to open it (sqlite, archives, logs).";
        s.lesson = "- Read the format specification and parse the raw bytes\n- Keep the damaged original untouched";
        s.derived_from = {ia};
        const long is = st.add(s);
        check(ia == 1 && ib == 2 && is == 3, "ids are assigned in order");
        auto h = st.search("sqlite", 5);
        check(h.size() == 2 && h[0].id == is, "at equal word overlap a strategy ranks above an episode");
        h = st.search("sqlite database malformed", 5);
        check(h.size() == 2 && h[0].id == ia, "more matching words outrank the strategy bonus");
        check(st.search("sqlite malformed", 5, "task-a").size() == 1, "a task's own record is not shown to it");
        check(st.search("kubernetes helm chart", 5).empty(), "no shared words, no hit");
        check(st.set_outcome("task-a", 0, "failed"), "outcome set from outside");
        Experience e;
        check(st.get(ia, &e) && e.outcome == "failed", "outcome stored");
        check(ExperienceStore::render(e, 4000).find("What failed") != std::string::npos && ExperienceStore::render(s, 4000).find("Principles") != std::string::npos,
              "episodes and strategies render in their own form");
        digest0 = st.freeze();
        check(st.add(b) == 0 && !st.set_outcome("task-b", 0, "failed"), "a frozen store refuses writes");
        check(st.digest() == digest0, "digest unchanged after refused writes");
    }
    {
        ExperienceStore st(dir);
        Experience e;
        check(st.size() == 3 && st.frozen() && st.digest() == digest0, "reopened: same records, still frozen, same digest");
        check(st.get(3, &e) && e.kind == "strategy" && e.derived_from.size() == 1, "strategy fields survive the round trip");
    }
    std::printf(failed ? "FAILED (%d)\n" : "ALL PASSED\n", failed);
    return failed != 0;
}
