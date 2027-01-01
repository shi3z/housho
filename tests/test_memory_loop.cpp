// record -> consolidate -> recall, with a scripted model
#include "housho/memory_loop.h"
#include <cstdio>
#include <cstdlib>
#include <filesystem>
using namespace housho;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); std::exit(1); } } while (0)

int main() {
    const std::string dir = std::filesystem::temp_directory_path().string() + "/housho-memloop-test";
    std::filesystem::remove_all(dir);
    EpisodicLog log(dir + "/ep");
    BrainVault vault(dir + "/brain");
    CHECK(command_status("ok\n[exit 0]") == 0);
    CHECK(command_status("CMake Error in x\nEXIT:0\n[exit 0]") == 1);       // a pipe hid it
    CHECK(command_status("I succeeded") == -1);

    auto call = [](const std::string & id, const std::string & cmd) {
        ChatMessage m;
        m.role = "assistant";
        m.calls = {ChatCall{"bash", {{"command", cmd}}, id}};
        return m;
    };
    auto result = [](const std::string & id, const std::string & out) { return ChatMessage{"tool", out, "", {}, "bash", id}; };
    std::vector<ChatMessage> msgs = {{"user", "build the blur project with cmake", "", {}, "", ""},
        call("1", "cmake -S . -B build"), result("1", "CMake Error: CUDA20 dialect\n[exit 1]"),
        call("2", "cmake -S . -B build -DCMAKE_CUDA_COMPILER=/opt/cuda-12.9/bin/nvcc"), result("2", "Configuring done\n[exit 0]")};
    std::set<uint64_t> seen;
    CHECK(record_chat(log, "u", "s1", "m", msgs, seen) == 5);
    CHECK(record_chat(log, "u", "s1", "m", msgs, seen) == 0);               // the history sent again adds nothing

    std::set<uint64_t> fresh;                                               // as after a restart that lost the marks
    CHECK(record_chat(log, "u", "s1", "m", msgs, fresh) == 0);
    int calls = 0;
    std::string solution = "cmake -DCMAKE_CUDA_COMPILER=/made/up/nvcc";
    auto llm = [&](const std::string &, const std::string &) { ++calls; return "TITLE: CUDA build\nAPPLIES_WHEN: cmake CUDA20\nSOLUTION: " + solution + "\n"; };
    CHECK(consolidate(log, vault, "u", llm).rejected == 1);                 // a path the episode never had
    CHECK(consolidate(log, vault, "u", llm).episodes == 0 && calls == 1);   // not asked twice
    msgs[0].content = "build the sharpen project with cmake";
    std::set<uint64_t> seen2;
    record_chat(log, "u", "s2", "m", msgs, seen2);
    solution = "cmake -S . -B build -DCMAKE_CUDA_COMPILER=/opt/cuda-12.9/bin/nvcc";
    CHECK(consolidate(log, vault, "u", llm).written == 1);

    auto count = [](const std::string & t) { return (int) t.size() / 3; };
    Recall r = recall(vault, log, "u", "s3", "notes", "the cmake build fails on CUDA20", 1024, {}, count);
    CHECK(r.ids.size() == 1 && r.text.find("cuda-12.9") != std::string::npos);
    CHECK(recall(vault, log, "u", "s3", "notes", "write a poem about autumn leaves", 1024, {}, count).text.empty());
    CHECK(recall(vault, log, "u", "s3", "notes", "the cmake build fails on CUDA20", 8, {}, count).text.empty());
    CHECK(recall(vault, log, "u", "s3", "rawlog", "the cmake build fails on CUDA20", 1024, {}, count).text.find("cuda-12.9") != std::string::npos);
    // outcome feedback: a note given to sessions that end in failure stops being recalled
    const std::string id = r.ids[0];
    auto use = [&](const std::string & sid, const std::string & status) {
        std::set<uint64_t> s;
        record_recall(log, "u", sid, {id});
        record_chat(log, "u", sid, "m", {call("9", "make x"), result("9", "out\n[exit " + status + "]")}, s);
        return consolidate(log, vault, "u", llm);
    };
    CHECK(use("ok1", "0").helped == 1);
    CHECK(consolidate(log, vault, "u", llm).helped == 0);                   // scored once
    for (const char * s : {"f1", "f2", "f3"}) CHECK(use(s, "2").failed == 1);
    BrainNote n;
    CHECK(vault.read_note(id, &n, false) && n.success_count == 1 && n.failure_count == 3 && n.status == "disputed");
    CHECK(recall(vault, log, "u", "s9", "notes", "the cmake build fails on CUDA20", 1024, {}, count).text.empty());
    // two calls in one turn keep their own results
    {
        std::set<uint64_t> s;
        ChatMessage two;
        two.role = "assistant";
        two.calls = {ChatCall{"bash", {{"command", "make alpha"}}, "a"}, ChatCall{"bash", {{"command", "make beta"}}, "b"}};
        record_chat(log, "u2", "p", "m", {two, result("a", "x\n[exit 1]"), result("b", "y\n[exit 0]"), call("c", "make alpha V=1"), result("c", "z\n[exit 0]")}, s);
        std::string seen_prompt;
        consolidate(log, vault, "u2", [&](const std::string &, const std::string & u) { seen_prompt = u; return std::string(); });
        CHECK(seen_prompt.find("FAIL $ make alpha\n") != std::string::npos && seen_prompt.find("OK   $ make beta") != std::string::npos);
    }
    // a long log: the newest experience is still found
    {
        std::set<uint64_t> s;
        std::vector<ChatMessage> many;
        for (int i = 0; i < 5200; ++i) many.push_back({"user", "filler line number " + std::to_string(i), "", {}, "", ""});
        record_chat(log, "u3", "old", "m", many, s);
        std::set<uint64_t> s2;
        record_chat(log, "u3", "new", "m", {{"user", "the zebrafish pipeline uses checkpoint kumquat", "", {}, "", ""}}, s2);
        CHECK(recall(vault, log, "u3", "q", "rawlog", "which checkpoint does the zebrafish pipeline use", 1024, {}, count).text.find("kumquat") != std::string::npos);
    }
    // Japanese has no spaces: a question still finds the sentence that answers it
    {
        std::set<uint64_t> s;
        record_chat(log, "u4", "a", "m", {{"user", "切替確認です。確認用の合言葉は SWITCH-abc123 です。「了解」とだけ答えてください。", "", {}, "", ""}}, s);
        CHECK(recall(vault, log, "u4", "q", "rawlog", "前の切替確認の合言葉は何でしたか。合言葉だけ答えてください。", 512, {}, count).text.find("abc123") != std::string::npos);
        CHECK(recall(vault, log, "u4", "q", "rawlog", "今日の天気はどうですか。教えてください。", 512, {}, count).text.empty());
    }
    {
        std::set<uint64_t> s;
        CHECK(record_chat(log, "u5", "a", "m", {{"tool", "[moved out of context to save room: output of bash]", "", {}, "", ""}}, s) == 0);
    }
    std::puts("memory loop: ALL PASSED");
    return 0;
}
