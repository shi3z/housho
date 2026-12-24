// Persistent memory store: write, reopen, search, traversal, crash-safe tail. No model or GPU needed.
#include "housho/memory.h"

#include <fcntl.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>

using namespace housho;

static int g_fail = 0;
static void check(bool ok, const std::string & what) {
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) g_fail++;
}

int main() {
    char tmpl[] = "/tmp/housho_mem_XXXXXX";
    const std::string dir = mkdtemp(tmpl);
    Addr a_user, a_call, a_result, a_decision;
    {
        MemoryStore m(dir);
        a_user = m.write(Kind::User, 1, 1, 0, "Add password reset to the auth module. Tokens must expire after 30 minutes.");
        a_call = m.write(Kind::ToolCall, 1, 1, a_user, "run: pytest tests/test_auth.py -k reset");
        a_result = m.write(Kind::ToolResult, 1, 1, a_call, "FAILED tests/test_auth.py::test_reset_token_expiry - AssertionError: token still valid after 1800s");
        a_decision = m.write(Kind::Decision, 1, 1, a_result, "Decision: store reset tokens hashed with SHA-256 in table password_resets, column expires_at in UTC.");
        m.write(Kind::Assistant, 2, 2, 0, "The issue list endpoint paginates with a cursor, not offsets.");
        for (int i = 0; i < 2000; ++i) {
            m.write(Kind::Note, 3, 3, 0, "filler note " + std::to_string(i) + " about module_" + std::to_string(i % 37) + " and its unit tests");
        }
        check(m.stats().segments == 2005, "2005 segments written");
        auto h = m.search("how are password reset tokens stored", 3);
        check(h.size() >= 2 && (h[0].addr == a_decision || h[1].addr == a_decision),
              "search finds the decision in the top 2 (hits " + std::to_string(h.empty() ? 0 : h[0].addr) + ", " + std::to_string(h.size() > 1 ? h[1].addr : 0) + ")");
        h = m.search("reset_token_expiry failure", 3, 1 << (int) Kind::ToolResult);
        check(!h.empty() && h[0].addr == a_result, "kind filter + identifier splitting (test_reset_token_expiry)");
        check(m.trace(a_decision) == std::vector<Addr>({a_result, a_call, a_user}), "trace walks decision -> result -> call -> user request");
        check(m.effects(a_call) == std::vector<Addr>({a_result}), "effects lists what a tool call caused");
        check(m.next(a_user) == a_call && m.prev(a_call) == a_user && m.prev(a_user) == 0, "prev/next follow one agent's timeline");
        check(m.search("cursor pagination", 2, -1, 1).empty() && !m.search("cursor pagination", 2, -1, 2).empty(), "agent filter");
    }
    {
        // a crash in the middle of an append leaves a torn record: reopening must keep everything before it
        const std::string path = dir + "/segments.log";
        int fd = open(path.c_str(), O_WRONLY | O_APPEND);
        const char junk[] = "HSEG-torn-record";
        check(write(fd, junk, sizeof(junk)) == (ssize_t) sizeof(junk), "appended a torn tail");
        close(fd);
        const auto t = std::chrono::steady_clock::now();
        MemoryStore m(dir);
        const double open_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
        check(m.stats().segments == 2005, "reopen after torn tail keeps 2005 segments (" + std::to_string(open_s * 1e3) + " ms)");
        Segment s;
        check(m.read(a_decision, &s) && s.kind == Kind::Decision && s.cause == a_result && s.text.find("SHA-256") != std::string::npos,
              "addresses are stable across reopen");
        const Addr a = m.write(Kind::Note, 1, 1, 0, "written after recovery");
        check(a == 2006 && m.prev(a) == a_decision, "appending continues after recovery");
        const auto t2 = std::chrono::steady_clock::now();
        for (int i = 0; i < 200; ++i) m.search("module_" + std::to_string(i % 37) + " unit tests", 8);
        const double per = std::chrono::duration<double>(std::chrono::steady_clock::now() - t2).count() / 200;
        std::printf("  search over %llu segments: %.1f us per query (top 8, with snippets)\n", (unsigned long long) m.stats().segments, per * 1e6);
    }
    for (const char * mode : {"off", "2", "3", "23", "h2", "h3", "h23"}) {
        setenv("HOUSHO_MEMORY_NGRAM", mode, 1);
        char t[] = "/tmp/housho_ng_XXXXXX";
        MemoryStore m(mkdtemp(t));
        const std::string v = mode;
        const Addr ja = m.write(Kind::Note, 1, 1, 0, "サーバーの起動時にプロセスIDを記録した。色は白。");
        const Addr code = m.write(Kind::ToolResult, 1, 1, 0, "src/auth/reset.py: E1042 parseDate failed, pid 52540");
        m.write(Kind::Note, 1, 1, 0, "画面の大きさを変更した");
        auto top = [&](const char * q) { auto h = m.search(q, 1); return h.empty() ? (Addr) 0 : h[0].addr; };
        check(top("src/auth/reset.py") == code && top("E1042") == code && top("52540") == code, v + ": path, error code, number");
        if (v != "off") {
            check(top("起動したプロセス") == ja, v + ": Japanese without spaces");
            // a trigram-only index cannot match a two-character word such as 記録 on its own
            check(m.search("記録", 1).empty() == (v == "3" || v == "h3"), v + ": two-character query");
            auto h = m.search("プロセス", 1);
            check(!h.empty() && h[0].snippet.find("プロセス") != std::string::npos, v + ": snippet");
        }
        if (v == "off" || v[0] == 'h') check(top("parse date") == code, v + ": identifier parts");
    }
    unsetenv("HOUSHO_MEMORY_NGRAM");
    std::printf("%s (%d failed)\n", g_fail ? "FAILED" : "ALL PASSED", g_fail);
    return g_fail ? 1 : 0;
}
