// What the agent runtime puts into a model's context, token for token, on the scripted engine (no GPU).
//
//   agent_prompt_golden <model.gguf> <golden file> [--write] [--only NAME] [--dump DIR]
//
// Each scenario runs the real runtime (scheduler, agent loop, tools on a scratch workspace) against the scripted
// engine of housho/engine_mock.h with the model's own tokenizer. The engine records every sequence in full: the
// prompts the runtime built and the scripted replies. The records of all scenarios are compared byte for byte with
// the golden file.
//
// The golden file for the old model family (tests/data/agent_prompts_chatml.golden) was written by this program built
// from the sources BEFORE the chat format layer existed (commit 31225f4 plus this test and the scripted engine); a
// later build that reproduces it has not changed a byte of what the old model is given. The scenarios are chosen to
// pass through every place where the runtime writes chat markup: system prompt variants, tool results, cut-off
// replies, forced end of thinking, dropped deliberation, compaction with and without a stable prefix, stall notices
// (appended and rebuilt), the lesson turn, thought fork with named lines of attack, forked and spawned workers.
//
// With a Muse Glimmer file the same program runs the Muse scenarios (scripted replies in that model's format) and
// compares with tests/data/agent_prompts_muse.golden, which is a regression record only (there is no "before").
#include "housho/agent.h"
#include "housho/engine.h"
#include "housho/engine_mock.h"

#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <sstream>

using namespace housho;
namespace fs = std::filesystem;

static int count(const std::string & s, const std::string & sub) {
    int n = 0;
    for (size_t p = s.find(sub); p != std::string::npos; p = s.find(sub, p + sub.size())) n++;
    return n;
}
static bool ends_with(const std::string & s, const std::string & t) { return s.size() >= t.size() && s.compare(s.size() - t.size(), t.size(), t) == 0; }
static std::string last_user(const std::string & prompt, const std::string & open) {
    const size_t p = prompt.rfind(open);
    return p == std::string::npos ? "" : prompt.substr(p);
}
static void replace_all(std::string & s, const std::string & a, const std::string & b) {
    for (size_t p = s.find(a); p != std::string::npos; p = s.find(a, p + b.size())) s.replace(p, a.size(), b);
}

// ---- the old model's syntax (scripted replies only; the runtime's own strings are what is under test)
static std::string q_call(const std::string & name, std::initializer_list<std::pair<const char *, std::string>> args) {
    std::string s = "<tool_call>\n<function=" + name + ">\n";
    for (const auto & a : args) s += std::string("<parameter=") + a.first + ">\n" + a.second + "\n</parameter>\n";
    return s + "</function>\n</tool_call>";
}
// ---- Muse Glimmer's syntax
static std::string m_call(const std::string & name, std::initializer_list<std::pair<const char *, std::string>> args, bool last = true) {
    std::string s = " to=" + name + "<|message|><atem:function_calls>\n<atem:invoke name=\"" + name + "\">\n";
    for (const auto & a : args) s += std::string("<atem:parameter name=\"") + a.first + "\">" + a.second + "</atem:parameter>\n";
    return s + "</atem:invoke>\n</atem:function_calls>" + (last ? "" : "<|eom|><|start|>assistant");
}

struct Scenario {
    std::string name;
    AgentConfig cfg;
    std::string task;
    std::function<mock::Reply(const std::string &)> script;
    std::string second_request;          // persistent agents: asked after the first answer
    std::string verify;                  // RuntimeConfig::verify_command
};

static std::string lines(const std::string & what, int n) {
    std::string s;
    for (int i = 1; i <= n; ++i) s += what + " line " + std::to_string(i) + "\n";
    return s;
}

static std::vector<Scenario> scenarios(bool muse) {
    std::vector<Scenario> v;
    // where a generation starts (a Muse turn has one header per message; only the first follows an end of turn)
    const std::string A = muse ? "<|eot|><|start|>assistant" : "<|im_start|>assistant";
    const std::string U = muse ? "<|start|>user" : "<|im_start|>user";
    const std::string E = muse ? "<|eot|>" : "<|im_end|>";
    // a reply: deliberation, then prose and calls. `calls` are (name, args) lists already in the family's syntax.
    auto say = [muse, E](const std::string & think, const std::string & text, const std::vector<std::string> & calls = {}) {
        mock::Reply r;
        r.end = E;
        if (muse) {
            if (!think.empty()) r.text += " to=self<|message|>" + think + "<|eom|><|start|>assistant";
            if (calls.empty()) {
                r.text += " to=user<|message|>" + text;
            } else {
                if (!text.empty()) r.text += " to=commentary<|message|>" + text + "<|eom|><|start|>assistant";
                for (const std::string & c : calls) r.text += c;
            }
        } else {
            r.text = think + "\n</think>\n\n" + text;
            for (const std::string & c : calls) r.text += (r.text.empty() || r.text.back() == '\n' ? "" : "\n\n") + c;
        }
        return r;
    };
    auto call = [muse](const std::string & name, std::initializer_list<std::pair<const char *, std::string>> args, bool last = true) {
        return muse ? m_call(name, args, last) : q_call(name, args);
    };

    {   // A: plain tool loop, default configuration, two calls in one reply
        Scenario s;
        s.name = "basic";
        s.task = "Create notes/a.txt with two lines, read it back and list the directory.";
        s.script = [=](const std::string & p) {
            switch (count(p, A)) {
                case 1: return say("I will write the file.", "Writing the file.", {call("write_file", {{"path", "notes/a.txt"}, {"content", "alpha\nbeta"}})});
                case 2: return say("Now read it and list.", "", {call("read_file", {{"path", "notes/a.txt"}}, false), call("list_dir", {{"path", "."}})});
                default: return say("All done.", "Done: the file has alpha and beta.");
            }
        };
        v.push_back(s);
    }
    {   // B: no deliberation, no memory tools, no workers, a role; cut-off replies, bad calls, a repeated call, the lesson turn
        Scenario s;
        s.name = "variants";
        s.cfg.reasoning = "off";
        s.cfg.memory_tools = false;
        s.cfg.can_spawn = false;
        s.cfg.role = "You are terse.";
        s.cfg.max_tokens = 60;
        s.cfg.experience_lesson = true;
        s.task = "List the workspace and say ok.";
        s.script = [=](const std::string & p) {
            const std::string u = last_user(p, U);
            mock::Reply r;
            r.end = E;
            const std::string pre = muse ? " to=user<|message|>" : "";
            // the lesson turn is started with the direct generation prompt: the reply is the body alone in both families
            if (u.find("For the experience archive") != std::string::npos) { r.text = "Kind: listing. Approach: list_dir. Check: output."; return r; }
            switch (count(p, A)) {
                case 1: r.text = pre + lines("This is a long plan that never acts", 20); r.end.clear(); return r;      // cut off, no call
                case 2: r.text = (muse ? " to=write_file<|message|><atem:function_calls>\n<atem:invoke name=\"write_file\">\n<atem:parameter name=\"path\">big.txt</atem:parameter>\n<atem:parameter name=\"content\">"
                                       : "<tool_call>\n<function=write_file>\n<parameter=path>\nbig.txt\n</parameter>\n<parameter=content>\n") + lines("payload", 30);
                        r.end.clear(); return r;                                                                        // cut off inside a call
                case 3: r.text = call("frobnicate", {{"x", "1"}}); return r;                                            // unknown tool
                case 4: r.text = call("write_file", {{"path", "only-path.txt"}}); return r;                             // missing parameter
                case 5: r.text = call("list_dir", {{"path", "."}}); return r;
                case 6: r.text = call("list_dir", {{"path", "."}}); return r;                                           // the same call again
                default: r.text = pre + "ok"; return r;
            }
        };
        v.push_back(s);
    }
    if (!muse) {
        {   // C1: fixed thinking budget: the runtime closes the think block
            Scenario s;
            s.name = "think_fixed";
            s.cfg.reasoning = "xhigh";
            s.cfg.think_budget = 12;
            s.task = "Write out.txt containing done.";
            s.script = [=](const std::string & p) {
                mock::Reply r;
                r.end = E;
                if (ends_with(p, "</think>\n\n") && !ends_with(p, "<think>\n\n</think>\n\n") && count(p, A) == 1) { r.text = call("write_file", {{"path", "out.txt"}, {"content", "done"}}); return r; }
                if (count(p, A) == 1) { r.text = lines("Let me think about this for a long while", 12); return r; }
                return say("Short.", "Written.");
            };
            v.push_back(s);
        }
        {   // C2: deliberation dropped from the context after the turn
            Scenario s;
            s.name = "strip";
            s.cfg.strip_thinking = true;
            s.task = "List the workspace, write s.txt containing x, then report.";
            s.script = [=](const std::string & p) {
                // the first turn carries the system prompt and is never stripped: the long deliberation comes in the second
                if (count(p, A) == 1) return say("List first.", "", {call("list_dir", {{"path", "."}})});
                if (p.find("wrote s.txt") == std::string::npos)
                    return say(lines("A long deliberation about where the file goes and what it contains", 14), "I write it now.", {call("write_file", {{"path", "s.txt"}, {"content", "x"}})});
                return say("ok", "Reported.");
            };
            v.push_back(s);
        }
        {   // C3: adaptive and dynamic budget with the productivity probe
            Scenario s;
            s.name = "think_dynamic_probe";
            s.cfg.think_budget = 16;
            s.cfg.think_adaptive = true;
            s.cfg.think_dynamic = true;
            s.cfg.think_probe = true;
            s.cfg.think_budget_max = 4000;
            s.task = "Write d.txt containing y.";
            s.script = [=](const std::string & p) {
                mock::Reply r;
                r.end = E;
                if (ends_with(p, "NEW_IDEA_SINCE_LAST_CHECKPOINT:")) { r.text = " no\nOPEN_QUESTIONS_LEFT: 0\nNEXT_ACTION_READY: yes\nGOING_BACK_TO_AN_IDEA_ALREADY_REJECTED: no"; return r; }
                if (ends_with(p, "</think>\n\n") && count(p, A) == 1) { r.text = call("write_file", {{"path", "d.txt"}, {"content", "y"}}); return r; }
                if (count(p, A) == 1) { r.text = lines("the same thought again", 40); return r; }
                return say("fine", "Done.");
            };
            v.push_back(s);
        }
    }
    for (int variant = 0; variant < 2; ++variant) {   // D: compaction and stall notices
        Scenario s;
        s.name = variant == 0 ? "compact_stable_append" : "compact_plain_rebuild";
        s.cfg.context_budget = muse ? 4200 : 3600;
        s.cfg.keep_recent = 500;
        s.cfg.working_memory = true;
        s.cfg.file_pages = true;
        s.cfg.stall_turns = 3;
        s.cfg.stable_prefix = variant == 0;
        s.cfg.stall_append = variant == 0;
        s.cfg.memory_tools = variant == 0;
        s.cfg.max_turns = 30;
        s.task = "Write three data files, read them, look around, then report.";
        s.script = [=](const std::string & p) {
            // the context is rebuilt in between, so the script goes by what exists on the record: files written and read so far
            const std::string u = p.substr(p.find(U) == std::string::npos ? 0 : p.find(U));
            auto did = [&](const std::string & what) { return u.find(what) != std::string::npos; };
            for (int i = 1; i <= 3; ++i) {
                const std::string f = "data/part" + std::to_string(i) + ".txt";
                if (!did("write_file " + f) && !did("wrote " + f) && !did(f + " (v") && count(u, f) < 2)
                    return say("Next file.", "", {call("write_file", {{"path", f}, {"content", lines("part " + std::to_string(i), 45)}})});
            }
            const int looks = count(u, "look/");
            if (looks < 8 && !did("Take the next concrete")) return say("Look around.", "", {call("list_dir", {{"path", "look/" + std::to_string(looks)}})});
            if (did("Take the next concrete") && !did("final/done.txt")) return say("Act.", "", {call("write_file", {{"path", "final/done.txt"}, {"content", "done"}})});
            return say("Finished.", "Report: three files written.");
        };
        v.push_back(s);
    }
    {   // E: thought fork with named lines of attack; the agent goes on in the adopted branch's state
        Scenario s;
        s.name = "thought_fork";
        s.cfg.thought_branches = 2;
        s.cfg.branch_diversify = true;
        s.cfg.branch_adopt_state = true;
        s.cfg.memory_tools = false;
        s.verify = "test -f fork.txt";
        s.task = "Look at the workspace, then create fork.txt containing the word branch.";
        s.script = [=](const std::string & p) {
            const std::string u = last_user(p, U);
            mock::Reply r;
            r.end = E;
            if (u.find("materially different ways") != std::string::npos) {
                r.text = "1. Write the file directly with write_file and stop.\n2. List the directory first, then write the file with write_file.";
                return r;
            }
            if (u.find("your attempt was the one kept") != std::string::npos) return say("Adopted.", "The file exists.");
            // the fork happens at the first write, which must not be the first turn (the state before it is what is forked)
            if (p.find("(no files)") == std::string::npos) return say("Look.", "", {call("list_dir", {{"path", "."}})});
            if (p.find("wrote fork.txt") != std::string::npos) return say("Written.", "Branch result: fork.txt written.");
            return say("Write it.", "", {call("write_file", {{"path", "fork.txt"}, {"content", "branch"}})});
        };
        v.push_back(s);
    }
    for (int variant = 0; variant < 2; ++variant) {   // F: one worker, forked from the lead's context or spawned empty
        Scenario s;
        s.name = variant == 0 ? "worker_fork" : "worker_spawn";
        s.cfg.max_workers = 1;
        s.task = "Have a worker write w.txt containing 42, then report.";
        s.script = [=](const std::string & p) {
            // a forked worker has the lead's context and is told so; a spawned one has never seen the lead's request
            const bool worker = p.find("You are now worker") != std::string::npos || p.find("Have a worker write") == std::string::npos;
            if (worker) {
                if (p.find("wrote w.txt") == std::string::npos) return say("My part.", "", {call("write_file", {{"path", "w.txt"}, {"content", "42"}})});
                return say("Done.", "w.txt written with 42.");
            }
            if (count(p, A) == 1) return say("Delegate.", "", {call(variant == 0 ? "fork" : "spawn", {{"id", "w"}, {"do", "Write the file w.txt in the workspace root with write_file; its content is exactly the two characters 42 and nothing else. Do not create any other file. When the file is written, reply with one line that says so."}, {"files", "w.txt"}})});
            if (p.find("[results from your workers]") != std::string::npos) return say("Result is in.", "The worker wrote w.txt.");
            return say("Wait.", "", {call("yield", {})});
        };
        v.push_back(s);
    }
    return v;
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <model.gguf> <golden file> [--write] [--only NAME] [--dump DIR]\n", argv[0]);
        return 2;
    }
    bool write = false;
    std::string only, dump;
    for (int i = 3; i < argc; ++i) {
        if (!strcmp(argv[i], "--write")) write = true;
        else if (!strcmp(argv[i], "--only") && i + 1 < argc) only = argv[++i];
        else if (!strcmp(argv[i], "--dump") && i + 1 < argc) dump = argv[++i];
    }
    setenv("HOUSHO_CHAT_DATE", "2026-12-24", 1);               // the Muse system turn prints the date
    char tmpl[] = "/tmp/housho_golden_XXXXXX";
    const char * base_env = getenv("TMPDIR");
    std::string base = mkdtemp(tmpl) ? std::string(tmpl) : std::string(base_env ? base_env : ".") + "/housho_golden";
    fs::create_directories(base);

    EngineConfig ec;
    ec.model_path = argv[1];
    ec.kv_unified = false;
    ec.n_seq_max = 16;
    ec.n_ctx = 16 * 32768;
    std::string all;
    bool muse = false;
    {
        Engine probe(ec);
        muse = probe.tokenize("<|start|>").size() == 1 && probe.tokenize("<|im_start|>").size() != 1;
    }
    mock::take_records();
    for (Scenario & s : scenarios(muse)) {
        if (!only.empty() && s.name != only) continue;
        const std::string dir = base + "/" + s.name;
        fs::create_directories(dir + "/work");
        std::vector<std::string> recs;
        AgentResult res;
        {
            Engine eng(ec);
            SchedConfig sc;
            sc.defrag_after = 0;             // no relocation: a sequence is recorded once
            sc.deterministic = true;
            Scheduler sched(eng, sc);
            MemoryStore mem(dir + "/memory");
            RuntimeConfig rc;
            rc.workspace = dir + "/work";
            rc.verify_command = s.verify;
            mock::set_script(s.script);
            {
                Runtime rt(sched, mem, rc);
                const AgentId a = rt.spawn(0, s.task, s.cfg);
                res = rt.join(a);
            }
        }
        recs = mock::take_records();
        std::sort(recs.begin(), recs.end());     // parallel agents release their sequences in no fixed order
        std::string block = "######## scenario " + s.name + ": status " + res.status + ", " + std::to_string(res.turns) + " turns, " + std::to_string(res.tool_calls) +
                            " tool calls, " + std::to_string(res.compactions) + " compactions, " + std::to_string(res.stalls) + " stalls, " + std::to_string(res.think_closes) +
                            " forced closes, " + std::to_string(res.think_strips) + " strips, " + std::to_string(res.cutoffs) + " cutoffs, " + std::to_string(res.branches) + " branches\n";
        for (size_t i = 0; i < recs.size(); ++i) block += "==== sequence " + std::to_string(i) + "\n" + recs[i] + "\n";
        replace_all(block, fs::canonical(dir + "/work").string(), "$WORK");
        replace_all(block, dir, "$DIR");
        if (s.name.rfind("worker_", 0) == 0) {
            // the lead and its worker write to the archive at the same time: which of them gets which address is a race
            std::string o;
            for (size_t i = 0; i < block.size(); ++i) {
                o += block[i];
                if (block[i] == '#' && i + 1 < block.size() && isdigit((unsigned char) block[i + 1])) {
                    o += 'N';
                    while (i + 1 < block.size() && isdigit((unsigned char) block[i + 1])) i++;
                }
            }
            block = o;
        }
        std::printf("%s", block.substr(0, block.find('\n') + 1).c_str());
        if (!dump.empty()) {
            fs::create_directories(dump);
            std::ofstream(dump + "/" + s.name + ".txt") << block;
        }
        all += block;
    }
    std::error_code ec2;
    fs::remove_all(base, ec2);
    if (write) {
        std::ofstream(argv[2]) << all;
        std::printf("wrote %s (%zu bytes)\n", argv[2], all.size());
        return 0;
    }
    if (!only.empty()) return 0;
    std::ifstream f(argv[2]);
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string want = ss.str();
    if (want == all) {
        std::printf("IDENTICAL to %s (%zu bytes)\n", argv[2], all.size());
        return 0;
    }
    size_t i = 0;
    while (i < want.size() && i < all.size() && want[i] == all[i]) i++;
    std::printf("DIFFERENT from %s: %zu bytes against %zu, first difference at byte %zu\n--- golden\n%s\n--- now\n%s\n", argv[2], all.size(), want.size(), i,
                want.substr(i > 200 ? i - 200 : 0, 500).c_str(), all.substr(i > 200 ? i - 200 : 0, 500).c_str());
    return 1;
}
