#!/usr/bin/env python3
"""Builds the common material and the assignments of the cooperative workload from a PUBLIC repository at a pinned
commit (llama.cpp, https://github.com/ggml-org/llama.cpp). Not a benchmark task, not an evaluation repository.

  make_material.py <repository checkout> <output directory> [--commit HASH]

Output:
  material.txt       repository structure, an index of the public C API (one declaration per line), README.md,
                     AGENTS.md, then include/llama.h in full. The driver cuts it to the common context length in tokens,
                     so a longer common context is the shorter one plus more material.
  assignments.json   64 assignments, each about a different function of the API index: the question and the
                     strings its answer must contain (see PROTOCOL.md: scoring).
  SOURCE             repository URL, commit, file hashes.
Files are read with `git show <commit>:<path>`, so the working tree of the checkout does not matter.
"""
import hashlib
import json
import os
import re
import subprocess
import sys

PINNED = "15dd768f9eafca0a24d9e2e063876d8034019a57"
N_ASSIGN = 64


def git(repo, *args):
    return subprocess.run(["git", "-C", repo] + list(args), check=True, capture_output=True, text=True).stdout


def declarations(header):
    text = re.sub(r"/\*.*?\*/", " ", header, flags=re.S)
    text = re.sub(r"//[^\n]*", " ", text)
    out, seen = [], set()
    for m in re.finditer(r"(?<![A-Z_(])LLAMA_API\s+([^;{}()]+?)\s*\b(llama_[a-z0-9_]+)\s*\(([^;{}]*?)\)\s*;", text):
        before = text[max(0, m.start() - 40):m.start()]
        if "DEPRECATED" in before:
            continue
        ret, name, params = (" ".join(m.group(i).split()) for i in (1, 2, 3))
        if name in seen or "(" in params or not ret:
            continue
        seen.add(name)
        out.append((ret, name, params))
    return out


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    repo, out = sys.argv[1], sys.argv[2]
    commit = sys.argv[sys.argv.index("--commit") + 1] if "--commit" in sys.argv else PINNED
    os.makedirs(out, exist_ok=True)
    files = {p: git(repo, "show", f"{commit}:{p}") for p in ("README.md", "AGENTS.md", "include/llama.h", "include/llama-cpp.h", "docs/build.md", "common/common.h")}
    # short, so that the structure and the 64 declarations of the assignments fit a 2K common context
    top = [n for n in git(repo, "ls-tree", "--name-only", commit).split() if not n.startswith(".")][:30]
    sub = {d: git(repo, "ls-tree", "--name-only", f"{commit}:{d}").split()[:10] for d in ("include", "src", "common", "tools", "examples")}
    decl = declarations(files["include/llama.h"])
    if len(decl) < N_ASSIGN:
        raise SystemExit(f"only {len(decl)} declarations found")

    m = "# Repository llama.cpp (commit " + commit[:12] + "): common material for all workers\n\n## Structure\n"
    m += "top level: " + " ".join(top) + "\n"
    for d, names in sub.items():
        m += d + "/: " + " ".join(names) + "\n"
    m += "\n## Public C API index (include/llama.h; one declaration per line)\n"
    for ret, name, params in decl:
        m += f"{ret} {name}({params});\n"
    for p in files:
        m += f"\n## File {p}\n" + files[p] + "\n"
    open(os.path.join(out, "material.txt"), "w").write(m)

    # the first N_ASSIGN declarations: they are inside the shortest common context (checked by the driver)
    assignments = []
    for k, (ret, name, params) in enumerate(decl[:N_ASSIGN]):
        assignments.append({
            "id": k,
            "function": name,
            "question": f"You are worker {k + 1}. Your part: the function `{name}`. From the public C API index in the common material, "
                        f"reply with exactly one line: the declaration of `{name}` as it stands in the index (return type, name, parameter list).",
            "expect": f"{ret} {name}({params})",
        })
    json.dump({"repository": "https://github.com/ggml-org/llama.cpp", "commit": commit, "assignments": assignments},
              open(os.path.join(out, "assignments.json"), "w"), indent=1)
    with open(os.path.join(out, "SOURCE"), "w") as f:
        f.write(f"repository https://github.com/ggml-org/llama.cpp\ncommit {commit}\n")
        for p, t in files.items():
            f.write(f"{hashlib.sha256(t.encode()).hexdigest()}  {p}\n")
        f.write(f"{hashlib.sha256(m.encode()).hexdigest()}  material.txt\ndeclarations {len(decl)}\n")
    print(f"material {len(m)} characters, {len(decl)} declarations, {len(assignments)} assignments")
    return 0


if __name__ == "__main__":
    sys.exit(main())
