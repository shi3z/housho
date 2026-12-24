// Output by reference (AgentConfig::output_ref, default off) on the scripted engine, CPU only.
//
//   output_ref_test <model.gguf>
//
// off : a long result is shown as before (head + "characters omitted" + tail), the tools out_read / out_grep are not
//       declared and a call to them is an unknown tool.
// on  : the same result is shown as a stub with a handle; out_read returns a range from the middle of the stored
//       output, out_grep finds a line there; a handle that is not a tool output, or does not exist, is refused; a
//       short result and a read_file result are shown unchanged; counters are set.
// A second session (its own archive) cannot read the first session's handle.
#include "housho/agent.h"
#include "housho/engine.h"
#include "housho/engine_mock.h"

#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>

using namespace housho;
namespace fs = std::filesystem;

static int g_fail = 0;
static void check(bool ok, const std::string & what) {
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) g_fail++;
}
static int count(const std::string & s, const std::string & sub) {
    int n = 0;
    for (size_t p = s.find(sub); p != std::string::npos; p = s.find(sub, p + sub.size())) n++;
    return n;
}
static bool has(const std::string & s, const std::string & sub) { return s.find(sub) != std::string::npos; }

int main(int argc, char ** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s <model.gguf>\n", argv[0]); return 2; }
    setenv("HOUSHO_CHAT_DATE", "2026-12-24", 1);
    char tmpl[] = "/tmp/housho_outref_XXXXXX";
    const std::string base = mkdtemp(tmpl) ? std::string(tmpl) : std::string("./housho_outref");
    EngineConfig ec;
    ec.model_path = argv[1];
    ec.kv_unified = false;
    ec.n_seq_max = 8;
    ec.n_ctx = 8 * 32768;
    bool muse = false;
    {
        Engine probe(ec);
        muse = probe.tokenize("<|start|>").size() == 1 && probe.tokenize("<|im_start|>").size() != 1;
    }
    const std::string A = muse ? "<|eot|><|start|>assistant" : "<|im_start|>assistant";
    const std::string E = muse ? "<|eot|>" : "<|im_end|>";
    auto call = [muse](const std::string & name, std::initializer_list<std::pair<const char *, std::string>> args) {
        std::string s;
        if (muse) {
            s = " to=" + name + "<|message|><atem:function_calls>\n<atem:invoke name=\"" + name + "\">\n";
            for (const auto & a : args) s += std::string("<atem:parameter name=\"") + a.first + "\">" + a.second + "</atem:parameter>\n";
            return s + "</atem:invoke>\n</atem:function_calls>";
        }
        s = "<tool_call>\n<function=" + name + ">\n";
        for (const auto & a : args) s += std::string("<parameter=") + a.first + ">\n" + a.second + "\n</parameter>\n";
        return s + "</function>\n</tool_call>";
    };
    auto say = [muse, E](const std::string & text, const std::string & c) {
        mock::Reply r;
        r.end = E;
        if (muse) r.text = c.empty() ? " to=user<|message|>" + text : c;
        else r.text = "ok\n</think>\n\n" + text + (c.empty() ? "" : "\n\n" + c);
        return r;
    };
    // the workspace: a 400-line file with one marked line in the middle, and a short file
    auto make_ws = [](const std::string & dir) {
        fs::create_directories(dir + "/work");
        std::ofstream f(dir + "/work/big.txt");
        for (int i = 1; i <= 400; ++i) f << (i == 200 ? "MIDDLE-MARKER error: needle-in-the-middle" : "filler text of line") << " " << i << "\n";
        std::ofstream g(dir + "/work/small.txt");
        g << "short\n";
    };
    // The session reads the big file through a listing tool that returns it whole: read_file with a large limit.
    auto run = [&](const std::string & name, AgentConfig cfg, std::function<mock::Reply(const std::string &)> script, AgentResult * res, const std::string & mem_dir = "") {
        const std::string dir = base + "/" + name;
        make_ws(dir);
        mock::take_records();
        {
            Engine eng(ec);
            SchedConfig sc;
            sc.defrag_after = 0;
            sc.deterministic = true;
            Scheduler sched(eng, sc);
            MemoryStore mem(mem_dir.empty() ? dir + "/memory" : mem_dir);
            RuntimeConfig rc;
            rc.workspace = dir + "/work";
            mock::set_script(script);
            Runtime rt(sched, mem, rc);
            const AgentId a = rt.spawn(0, "Look at big.txt.", cfg);
            *res = rt.join(a);
        }
        std::string all;
        for (const std::string & r : mock::take_records()) all += r + "\n";
        return all;
    };
    AgentConfig base_cfg;
    base_cfg.can_spawn = false;
    base_cfg.context_budget = 0;
    base_cfg.tool_output_chars = 6000;

    std::printf("output by reference, %s syntax\n", muse ? "Muse" : "chatml");
    // the handle the first long result gets (the archive numbers segments: 1 task, 2 assistant, 3 call, 4 result)
    {   // ---- off (default)
        AgentResult r;
        const std::string rec = run("off", base_cfg, [&](const std::string & p) {
            switch (count(p, A)) {
                case 1: return say("", call("read_file", {{"path", "big.txt"}, {"limit", "1000"}}));
                case 2: return say("", call("out_read", {{"ref", "4"}, {"line", "198"}, {"count", "5"}}));
                default: return say("done", "");
            }
        }, &r);
        check(!has(rec, "out_read(ref") && !has(rec, "Show lines of a stored tool output"), "off: out_read / out_grep are not declared and no stub is shown");
        check(has(rec, "characters omitted ...]") && has(rec, "[full output archived at #"), "off: the long result is cut as before");
        check(has(rec, "error: unknown tool 'out_read'"), "off: a call to out_read is an unknown tool");
        check(r.out_refs == 0 && r.out_ref_reads == 0 && r.out_ref_hidden_chars == 0, "off: counters stay 0");
    }
    AgentConfig on = base_cfg;
    on.output_ref = true;
    on.output_ref_files = true;
    {   // ---- on
        AgentResult r;
        const std::string rec = run("on", on, [&](const std::string & p) {
            switch (count(p, A)) {
                case 1: return say("", call("read_file", {{"path", "big.txt"}, {"limit", "1000"}}));
                case 2: return say("", call("out_read", {{"ref", "4"}, {"line", "198"}, {"count", "5"}}));
                case 3: return say("", call("out_grep", {{"ref", "4"}, {"text", "needle-in"}}));
                case 4: return say("", call("out_read", {{"ref", "1"}}));
                case 5: return say("", call("out_read", {{"ref", "99999"}}));
                case 6: return say("", call("read_file", {{"path", "small.txt"}}));
                case 7: return say("", call("out_grep", {{"ref", "4"}, {"text", "no-such-text-anywhere"}}));
                default: return say("done", "");
            }
        }, &r);
        check(has(rec, "Show lines of a stored tool output") && has(rec, "Find the lines of a stored tool output"), "on: out_read and out_grep are declared");
        check(has(rec, "[output kept outside the context: ") && has(rec, " 400 lines, ref #4. Below: lines 1-10, 1 of 1 other lines that look like errors or warnings, lines 386-400."),
              "on: the long result is a stub with size, line count and handle");
        check(has(rec, "200: MIDDLE-MARKER error: needle-in-the-middle 200\n[...]"), "on: the error-like line of the hidden middle is listed with its number");
        check(!has(rec, "filler text of line 150\n") && has(rec, "filler text of line 5\n") && has(rec, "filler text of line 400"), "on: head and tail are shown, the middle is not");
        check(!has(rec, "characters omitted ...]"), "on: no blind cut");
        check(has(rec, "[lines 198-202 of 400]\nfiller text of line 198\nfiller text of line 199\nMIDDLE-MARKER error: needle-in-the-middle 200\nfiller text of line 201\nfiller text of line 202\n"),
              "on: out_read returns the asked range from the middle of the stored output");
        check(has(rec, "[1 matching lines]\n200: MIDDLE-MARKER error: needle-in-the-middle 200\n"), "on: out_grep finds the line with its number");
        check(has(rec, "error: #1 is not a tool output"), "on: a handle of a segment that is not a tool output is refused");
        check(has(rec, "error: no stored output with that ref"), "on: an unknown handle is refused");
        check(has(rec, "\nshort\n"), "on: a short result is shown unchanged");
        check(has(rec, "no line contains that text (400 lines searched)"), "on: out_grep without a hit says so");
        check(r.out_refs == 1 && r.out_ref_reads == 2 && r.out_ref_hidden_chars > 5000, "on: counters (1 stub, 2 reads that returned text, hidden bytes)");
    }
    {   // ---- on, read_file excluded (the default of the switch): the file read is shown as without the switch
        AgentConfig c = on;
        c.output_ref_files = false;
        AgentResult r;
        const std::string rec = run("on_nofiles", c, [&](const std::string & p) {
            switch (count(p, A)) {
                case 1: return say("", call("read_file", {{"path", "big.txt"}, {"limit", "1000"}}));
                default: return say("done", "");
            }
        }, &r);
        check(has(rec, "characters omitted ...]") && !has(rec, "[output kept outside the context"), "on without output_ref_files: a read_file result is cut as before");
        check(r.out_refs == 0, "on without output_ref_files: no stub counted");
    }
    {   // ---- another session: its archive is its own, the first session's handle #4 is not the big output
        AgentResult r;
        const std::string rec = run("other", on, [&](const std::string & p) {
            switch (count(p, A)) {
                case 1: return say("", call("read_file", {{"path", "small.txt"}}));
                case 2: return say("", call("out_read", {{"ref", "4"}}));
                case 3: return say("", call("out_grep", {{"ref", "40"}, {"text", "needle"}}));
                default: return say("done", "");
            }
        }, &r);
        check(!has(rec, "needle-in-the-middle") && !has(rec, "filler text of line"), "other session: nothing of the first session's stored output can be read");
        check(has(rec, "error: no stored output with that ref"), "other session: a handle that does not exist in its archive is refused");
    }
    fs::remove_all(base);
    std::printf(g_fail ? "OUTPUT_REF FAILED (%d)\n" : "OUTPUT_REF OK\n", g_fail);
    return g_fail ? 1 : 0;
}
