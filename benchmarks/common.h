// Shared by the software benchmarks: running the hidden tests of a project against a workspace.
#pragma once

#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

static inline std::string run_capture(const std::string & cmd) {
    std::string out;
    FILE * f = popen((cmd + " 2>&1").c_str(), "r");
    if (!f) return out;
    char buf[4096];
    size_t n;
    while ((n = fread(buf, 1, sizeof(buf), f)) > 0) out.append(buf, n);
    pclose(f);
    return out;
}

// Runs the hidden tests of stages 1..upto against a read-only view of the workspace. Returns passed/total per stage.
static inline std::vector<std::pair<int, int>> evaluate(const std::string & image, const std::string & workspace, const std::string & hidden, int upto,
                                                 std::string * log) {
    std::vector<std::pair<int, int>> out;
    for (int s = 1; s <= upto; ++s) {
        const std::string cmd = "docker run --rm --network none --cap-drop ALL --memory 2g --pids-limit 256 -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/work "
                                "--tmpfs /tmp:exec -v " + workspace + ":/work:ro -v " + hidden + ":/hidden:ro -w /hidden " + image +
                                " timeout -s KILL 180 python3 -m unittest -v test_stage" + std::to_string(s);
        const std::string r = run_capture(cmd);
        int ok = 0, total = 0;
        std::istringstream is(r);
        std::string line;
        while (std::getline(is, line)) {
            const bool is_test = line.rfind("test_", 0) == 0 && line.find(" ... ") != std::string::npos;
            if (!is_test) continue;
            total++;
            if (line.size() >= 2 && line.compare(line.size() - 2, 2, "ok") == 0) ok++;
        }
        // count the tests in the file, so that a suite that cannot even be imported scores 0 of N and not 0 of 0
        int defined = 0;
        std::ifstream f(hidden + "/test_stage" + std::to_string(s) + ".py");
        while (std::getline(f, line)) defined += line.find("    def test_") == 0;
        out.push_back({ok, std::max(total, defined)});
        if (log) *log += "---- stage " + std::to_string(s) + " tests ----\n" + r + "\n";
    }
    return out;
}


// The stage texts of a project directory (stages.md, sections that start with "=== STAGE").
static inline std::vector<std::string> read_stages(const std::string & dir) {
    std::vector<std::string> out;
    std::ifstream f(dir + "/stages.md");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("=== STAGE", 0) == 0) out.emplace_back();
        else if (!out.empty()) out.back() += line + "\n";
    }
    return out;
}
