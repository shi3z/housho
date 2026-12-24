#!/usr/bin/env python3
"""Duplication census of tool calls and census of tool-output tokens, from finished jobs. Log analysis only.

Two levels of one session are read:
  relay level   serve/sN/session.json "trace": every command that left the server for the harness (the model's `run`
                commands AND the runtime's own: file reads, stamps, listings, writes, branch management). It has the
                start time, the duration, the exit code, the size of the output and its first 2,000 bytes.
  model level   serve/sN/memory/segments.log: every tool call of the model (tool + arguments) with its COMPLETE result.

Identity of two relay outputs is a PROXY (exit code, byte length, first 2,000 bytes); model-level identity is exact.
Read-only is decided by the strict allowlist of readonly_class() (the same grammar as include/housho/tool_dedup.h;
both are checked against tests/data/tool_dedup_cases.tsv); every other command counts as side-effecting.
"Policy replay" is the prototype's rule replayed over the log: a read-only command is served from the cache when the
same scope (session, sandbox) ran the same string before, no non-allowlisted command started in that scope since, and
the stored result is younger than the TTL. Nothing here executes a command or a model.

Only aggregates are written (counts, seconds, tokens, tool names, command classes): no command text, no output.

  scripts/tool_dedup_census.py --set NAME job_dir [job_dir ...] [--tokenizer bin --model m.gguf] [--out dir]
"""
import argparse
import collections
import concurrent.futures
import difflib
import glob
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tool_output_replay import read_segments, shown_today, classify, make_stub, RESULT_KINDS  # noqa: E402

# ---------------------------------------------------------------- strict read-only allowlist ----------------------
SAFE_VARS = {"HOME", "PWD", "PATH", "USER", "SHELL", "LANG"}
REDIR_OK = {"2>/dev/null", "2>&1", ">/dev/null", "&>/dev/null"}
ANY_ARGS = set("cat head wc ls pwd nl cut tr tac rev fold expand column basename dirname realpath readlink du df md5sum sha1sum sha256sum "
               "cksum diff cmp od hexdump strings stat test [ true false echo grep egrep fgrep id whoami uname nproc arch printenv which type "
               "nm readelf objdump".split())
VERSION_OF = set("python python3 gcc g++ cc make cmake node npm pip pip3 git java go rustc cargo bash ocaml opam R perl ruby clang".split())
FIND_BAD = {"-exec", "-execdir", "-ok", "-okdir", "-delete", "-fprint", "-fprint0", "-fprintf", "-fls"}
GIT_OK = {"log", "show", "rev-parse", "ls-files", "ls-tree", "cat-file"}
SED_PRINT = re.compile(r"^(\d+|\$)(,(\d+|\$|\+\d+))?p$")
VOLATILE = ("/proc", "/sys", "/dev")


def shell_split(cmd):
    """-> list of segments (each a list of words), or None when the command uses anything outside the grammar."""
    segs, words, cur, have, i, n = [], [], "", False, 0, len(cmd)

    def end_word():
        nonlocal cur, have
        if have:
            words.append(cur)
        cur, have = "", False

    def end_seg():
        end_word()
        if not words:
            return False
        segs.append(list(words))
        words.clear()
        return True

    def dollar(j):                       # cmd[j] == '$': only $NAME of a fixed list
        m = re.match(r"\$([A-Za-z_][A-Za-z0-9_]*)", cmd[j:])
        if m:
            return m.group(1) in SAFE_VARS and len(m.group(0))
        return 1 if (j + 1 >= n or cmd[j + 1] in ' \t\n"|/.,:=^\\') else 0   # a literal $ (end of a pattern)

    while i < n:
        c = cmd[i]
        if c == "'":
            j = cmd.find("'", i + 1)
            if j < 0:
                return None
            cur += cmd[i + 1:j]
            have, i = True, j + 1
        elif c == '"':
            i += 1
            have = True
            while i < n and cmd[i] != '"':
                if cmd[i] == "`":
                    return None
                if cmd[i] == "$":
                    k = dollar(i)
                    if not k:
                        return None
                    cur += cmd[i:i + k]
                    i += k
                    continue
                if cmd[i] == "\\" and i + 1 < n:
                    cur += cmd[i:i + 2] if cmd[i + 1] not in '"\\$`' else cmd[i + 1]
                    i += 2
                    continue
                cur += cmd[i]
                i += 1
            if i >= n:
                return None
            i += 1
        elif c == "\\":
            if i + 1 >= n or cmd[i + 1] == "\n":
                return None
            cur += cmd[i + 1]
            have, i = True, i + 2
        elif c in " \t":
            end_word()
            i += 1
        elif c in "|;\n" or cmd.startswith("&&", i):
            if cmd.startswith("&>/dev/null", i) and not have:
                i += 11
                continue
            if not end_seg():
                return None
            i += 2 if (cmd.startswith("||", i) or cmd.startswith("&&", i)) else 1
            if c in ";\n":                                   # a trailing ; or newline is fine
                while i < n and cmd[i] in " \t\n":
                    i += 1
                if i >= n:
                    return segs
        elif c in "<`(){}&#" and not (c == "#" and have):
            if cmd.startswith("&>/dev/null", i) and not have:
                i += 11
                continue
            return None
        elif c == ">" or (c in "12" and not have and i + 1 < n and cmd[i + 1] == ">"):
            m = re.match(r"(2>\s*/dev/null|2>&1|1?>\s*/dev/null)(?=[\s|;&]|$)", cmd[i:])
            if not m or have:
                return None
            i += len(m.group(0))
        elif c == "$":
            k = dollar(i)
            if not k:
                return None
            cur += cmd[i:i + k]
            have, i = True, i + k
        else:
            cur += c
            have, i = True, i + 1
    if not end_seg():
        return None
    return segs


def segment_ok(w):
    head, args = w[0], w[1:]
    if "=" in head or "/" in head:                     # an environment assignment, or a program given by path
        return False
    if any(a.startswith(VOLATILE) for a in args):
        return False
    if head in ANY_ARGS:
        return True
    if head == "cd":
        return len(args) <= 1
    if head in ("hostname", "env"):
        return not args
    if head == "tail":
        return not any(a in ("--follow", "--retry") or a.startswith("--follow=") or (re.match(r"^-[A-Za-z]", a) and re.search(r"[fF]", a.split("=")[0]) and not a.startswith("--")) for a in args)
    if head == "rg":
        return not any(a.startswith("--pre") for a in args)
    if head == "find":
        return not any(a in FIND_BAD for a in args)
    if head == "sort":
        return not any(a.startswith(("--output", "--compress-program", "--files0-from")) or (re.match(r"^-[A-Za-z]", a) and "o" in a) for a in args)
    if head == "uniq":
        return sum(1 for a in args if not a.startswith("-")) <= 1
    if head == "xxd":
        return not any(re.match(r"^-\w*r", a) for a in args) and sum(1 for a in args if not a.startswith("-")) <= 1
    if head == "file":
        return not any(a in ("-C", "--compile") for a in args)
    if head == "tree":
        return not any(a.startswith("-o") for a in args)
    if head == "command":
        return len(args) == 2 and args[0] in ("-v", "-V")
    if head == "sed":
        scripts, files, k, quiet = [], 0, 0, False
        while k < len(args):
            a = args[k]
            if a == "-n":
                quiet = True
            elif a == "-e" and k + 1 < len(args):
                scripts.append(args[k + 1])
                k += 1
            elif a == "-E" or a == "-r":
                pass
            elif a.startswith("-"):
                return False
            elif not scripts:
                scripts.append(a)
            else:
                files += 1
            k += 1
        if not scripts:
            return False
        for s in scripts:
            if SED_PRINT.match(s) and quiet:
                continue
            if len(s) > 3 and s[0] == "s" and not s[1].isalnum() and s[1] not in "\\\n":
                parts = s[2:].split(s[1])
                if len(parts) == 3 and "\n" not in s and re.fullmatch(r"[gIp0-9]*", parts[2]) and not any(p.endswith("\\") for p in parts[:2]):
                    continue
            return False
        return True
    if head == "git":
        a = list(args)
        while a and a[0] in ("--no-pager",):
            a.pop(0)
        if len(a) >= 2 and a[0] == "-C":
            a = a[2:]
        return bool(a) and a[0] in GIT_OK and not any(x.startswith(("--output", "--ext-diff", "--textconv")) or x == "-c" for x in a)
    if head == "dpkg":
        return bool(args) and args[0] in ("-l", "-L", "-s", "-S", "--list", "--listfiles", "--status")
    if head in ("pip", "pip3") and args and args[0] in ("list", "show", "freeze"):
        return True
    if head in VERSION_OF:
        return args in (["--version"], ["-V"])
    return False


def readonly_class(cmd):
    """'ro' when every part of the command is on the allowlist, else 'se' (side-effecting or unknown)."""
    if len(cmd) > 4000 or not cmd.strip():
        return "se"
    segs = shell_split(cmd)
    if not segs:
        return "se"
    return "ro" if all(segment_ok(s) for s in segs) else "se"


# ---------------------------------------------------------------- relay entries ----------------------------------
RUNTIME = [("fs_stamp", re.compile(r"^stat -c '%s %Y' -- ")), ("fs_read", re.compile(r"^test -f '.*' && head -c 4000000 -- ")),
           ("fs_write", re.compile(r'^mkdir -p "\$\(dirname ')), ("fs_write", re.compile(r"^printf %s '[A-Za-z0-9+/=]*' \| base64 -d >> ")),
           ("fs_list", re.compile(r"^cd '.*' && find \. \\\( -name \.git -o -name __pycache__")), ("fs_remove", re.compile(r"^test -f '.*' && rm -f -- ")),
           ("bg_start", re.compile(r"^nohup bash -lc ")), ("branch_mgmt", re.compile(r"^(rm -rf '/tmp/housho-branches/|cd '?[^ ]+'? && find \. -type f \| while )"))]
BRANCH_CD = re.compile(r"^cd '(/tmp/housho-branches/\d+/(\d+))' && ")
BRANCH_ANY = re.compile(r"/tmp/housho-branches/\d+/(\d+)")
KNOWN_TOOLS = set("run run_background read_file write_file edit_file delete_file list_dir set_notes mem_search mem_read mem_prev mem_next mem_trace mem_pin mem_release mem_write "
                  "exp_search exp_read spawn fork join yield cancel send receive file_lock file_unlock".split())
PROBE = re.compile(r"^(pwd|ls|ll|whoami|id|uname|hostname|env|printenv|which|type|nproc|arch|df|echo|cat /etc/os-release)\b|--version$| -V$")


def kind_of(e):
    if e.get("op") and e["op"] != "exec":
        return "sandbox_op"
    for k, rx in RUNTIME:
        if rx.match(e["command"]):
            return k
    return "run"


def load_job(job):
    sessions = []
    for sp in sorted(glob.glob(os.path.join(job, "serve", "s*", "session.json")), key=lambda p: int(re.search(r"/s(\d+)/", p).group(1))):
        sid = os.path.basename(os.path.dirname(sp))
        try:
            ses = json.load(open(sp))
        except Exception:
            continue
        tp = os.path.join(job, "serve", "ledger", sid + ".turns.jsonl")
        turns = [json.loads(l) for l in open(tp) if l.strip()] if os.path.exists(tp) else []
        seg_path = os.path.join(os.path.dirname(sp), "memory", "segments.log")
        segs = read_segments(seg_path) if os.path.exists(seg_path) else []
        t0 = (turns[0]["unix_ms"] / 1000.0 - turns[0]["t_s"]) if turns else (segs[0]["time"] if segs else 0.0)
        relay = []
        for e in ses.get("trace", []):
            k = kind_of(e)
            cmd = e["command"]
            m = BRANCH_CD.match(cmd)
            sbx = int(e.get("sandbox", 0) or 0)
            b = BRANCH_ANY.search(cmd)
            branch = sbx if sbx else (int(b.group(1)) + 1 if b and k != "branch_mgmt" else 0)     # 0: the session's own workspace
            ro = "se" if k in ("fs_write", "fs_remove", "bg_start", "branch_mgmt", "sandbox_op") else readonly_class(cmd)
            head = e.get("output_head", "")
            relay.append(dict(t=t0 + e["t"], dur=e["dur_s"], cmd=cmd, kind=k, ro=ro, sbx=sbx, branch=branch, exit=e["exit_code"], nbytes=e["output_bytes"],
                              sig=(e["exit_code"], e["output_bytes"], hashlib.md5(head.encode("utf-8", "replace")).hexdigest()),
                              head=head, bdir=m.group(1) if m else (b.group(0) if b else ""), cls=classify("run", cmd) if k == "run" else k))
        by_addr = {s["addr"]: s for s in segs}
        calls = []
        for s in segs:
            if s["kind"] not in RESULT_KINDS or s["cause"] not in by_addr or by_addr[s["cause"]]["kind"] != "tool_call":
                continue
            call = by_addr[s["cause"]]
            name = call["text"].split(b"\n", 1)[0].decode("utf-8", "replace")
            m = re.search(rb"\n  command: (.*)", call["text"], re.S)
            command = m.group(1).decode("utf-8", "replace") if m else ""
            out = s["text"]
            if name == "write_file" and s["kind"] == "file_change":
                nl = out.find(b"\n")
                out = out[:nl] + b" (" + str(len(out) - nl - 1).encode() + b" bytes)"
            if name == "run":
                ro = readonly_class(command)
            elif name in ("read_file", "list_dir"):
                ro = "ro"
            elif name.startswith(("mem_", "exp_")) and name not in ("mem_write", "mem_pin", "mem_release"):
                ro = "mem"                                            # in-process, never reaches the container
            else:
                ro = "se"
            calls.append(dict(addr=s["addr"], agent=s["agent"], name=name, command=command, key=(name, call["text"]), t_call=call["time"], t_res=s["time"],
                              full=out, shown=shown_today(out, s["addr"]), ro=ro, cls=classify(name, command),
                              refused=out.startswith(b"error: you already made exactly this call"), kind=s["kind"]))
        ev = ses.get("events", [])
        comp_t = sorted(t0 + e["t"] for e in ev if e.get("event") == "compaction")
        sessions.append(dict(sid=sid, ses=ses, turns=turns, relay=relay, calls=calls, t0=t0, comp_t=comp_t, task=ses.get("options", {}).get("task_id", "")))
    return sessions


class Tok:
    def __init__(self, binary, model):
        self.binary, self.model, self.cache = binary, model, {}
        self.exact = bool(binary and model and os.path.exists(binary) and os.path.exists(model))

    def _one(self, text):
        with tempfile.NamedTemporaryFile(suffix=".txt") as f:
            f.write(text)
            f.flush()
            r = subprocess.run([self.binary, self.model, f.name], capture_output=True)
        return len(r.stdout.split())

    def count_many(self, texts):
        todo = [t for t in dict.fromkeys(texts) if t not in self.cache]
        if not self.exact:
            for t in todo:
                self.cache[t] = int(round(len(t) / 3.0))
            return
        with concurrent.futures.ThreadPoolExecutor(12) as ex:
            for t, c in zip(todo, ex.map(self._one, todo)):
                self.cache[t] = c

    def n(self, text):
        return self.cache[text]


def pct(v, q):
    if not v:
        return 0
    v = sorted(v)
    return v[min(len(v) - 1, int(round(q / 100.0 * (len(v) - 1))))]


class DedupPolicy:
    """Reference model of the single-flight rule (design sketch of docs/tool-dedup-study.md; not runtime code).
    Key = (sandbox, permission scope, working directory, environment, command). A command that is not on the
    allowlist is never looked up or stored and bumps the generation of its sandbox when it starts."""

    def __init__(self, ttl):
        self.ttl, self.gen, self.cache, self.flying = ttl, collections.Counter(), {}, {}
        self.stats = collections.Counter()

    def call(self, sandbox, scope, cwd, env, cmd, t, dur, result):
        """-> ('exec' | 'hit' | 'coalesced', result served)."""
        if readonly_class(cmd) != "ro":
            self.gen[sandbox] += 1
            self.stats["invalidations"] += 1
            return "exec", result
        self.stats["lookups"] += 1
        key, g = (sandbox, scope, cwd, env, cmd), self.gen[sandbox]
        f = self.flying.get(key)
        if f and f[0] == g and f[1] + f[2] > t:
            self.stats["coalesced"] += 1
            return "coalesced", f[3]
        c = self.cache.get(key)
        if c and c[0] == g and t - (c[1] + c[2]) <= self.ttl:
            self.stats["hits"] += 1
            return "hit", c[3]
        self.flying[key] = self.cache[key] = (g, t, dur, result)
        return "exec", result


def policy_replay(relay, ttl, scope_of):
    """The rule over one session's relay entries in start order. Returns hits, seconds, stale hits, coalesced."""
    P = DedupPolicy(ttl)
    R = collections.Counter(hit_s=0.0, coalesced_s=0.0)
    for e in sorted(relay, key=lambda x: x["t"]):
        how, served = P.call(scope_of(e), "session", "", "", e["cmd"], e["t"], e["dur"], e["sig"]) if e["ro"] == "ro" else P.call(scope_of(e), "session", "", "", "\0not-allowlisted", e["t"], e["dur"], e["sig"])
        if how == "hit":
            R["hit_s"] += e["dur"]
            R["hit_bytes"] += e["nbytes"]
        elif how == "coalesced":
            R["coalesced_s"] += e["dur"]
        R["stale"] += how != "exec" and served != e["sig"]
    R.update(P.stats)
    for k in ("hits", "coalesced", "stale", "invalidations", "lookups", "hit_bytes"):
        R[k] += 0
    return dict(R)


def census(job, sessions, tok):
    J = collections.OrderedDict(job=os.path.basename(job.rstrip("/")), sessions=len(sessions))
    # ---- totals from the session results (MEASURED)
    res = [s["ses"].get("result", {}) for s in sessions]
    g = lambda k: sum(float(r.get(k, 0) or 0) for r in res)
    new_prefill = sum(sum(t["prompt"] for t in s["turns"]) for s in sessions)
    cached = sum(sum(t.get("prompt_cached", 0) for t in s["turns"]) for s in sessions)
    J["agent_wall_s"] = round(g("wall_s"), 1)
    J["run_wall_s"] = round(max((s["t0"] + float(s["ses"].get("result", {}).get("wall_s", 0) or 0)) for s in sessions) - min(s["t0"] for s in sessions), 1) if sessions else 0
    J["generated_tokens"] = int(g("generated_tokens"))
    J["prompt_new"] = int(new_prefill)                              # ledger: first evaluation of new prompt text (initial + results + notes)
    J["prompt_new_cached"] = int(cached)
    J["prompt_rebuild"] = int(g("compact_evaluated"))               # evaluated again after a compaction
    J["prompt_rows_evaluated"] = int(new_prefill - cached + g("compact_evaluated"))
    J["pf_tool"], J["pf_mem"], J["pf_initial"] = int(g("pf_tool")), int(g("pf_mem")), int(g("pf_initial"))
    J["repeat_calls_refused"] = int(g("repeat_calls"))
    J["rereads"] = int(g("rereads"))

    # ---- relay level
    relay_all = [(s, e) for s in sessions for e in s["relay"]]
    R = collections.OrderedDict(entries=len(relay_all), seconds=round(sum(e["dur"] for _, e in relay_all), 1))
    by_kind = collections.defaultdict(lambda: [0, 0.0])
    by_ro = collections.defaultdict(lambda: [0, 0.0])
    for _, e in relay_all:
        k = e["kind"] if e["kind"] != "run" else "run_" + e["ro"]
        by_kind[k][0] += 1
        by_kind[k][1] += e["dur"]
        by_ro[e["ro"]][0] += 1
        by_ro[e["ro"]][1] += e["dur"]
    R["by_kind"] = {k: [v[0], round(v[1], 1)] for k, v in sorted(by_kind.items())}
    R["read_only"] = [by_ro["ro"][0], round(by_ro["ro"][1], 1)]
    R["side_effect_or_unknown"] = [by_ro["se"][0], round(by_ro["se"][1], 1)]
    dup = collections.Counter()
    dup_s = collections.Counter()
    overlap_in_session = 0
    for s in sessions:
        seen = {}
        rel = sorted(s["relay"], key=lambda x: x["t"])
        for i, e in enumerate(rel):
            key = (e["sbx"], e["cmd"])
            if key in seen:
                p = seen[key]
                same = p["sig"] == e["sig"]
                simult = p["t"] + p["dur"] > e["t"]
                tag = ("ro" if e["ro"] == "ro" else "se") + ("_same" if same else "_diff")
                dup[tag] += 1
                dup_s[tag] += e["dur"]
                dup["simultaneous"] += simult
                dup["internal" if e["kind"] != "run" else "model_run"] += 1
            seen[key] = e
            for f in rel[i + 1:]:
                if f["t"] >= e["t"] + e["dur"]:
                    break
                overlap_in_session += 1
    R["dup_within_session"] = dict(dup)
    R["dup_within_session_s"] = {k: round(v, 1) for k, v in dup_s.items()}
    R["overlapping_pairs_within_session"] = overlap_in_session
    R["policy"] = {}
    for ttl in (2.0, 30.0, 300.0, 1e9):
        tot = collections.Counter()
        for s in sessions:
            for k, v in policy_replay(s["relay"], ttl, lambda e: e["sbx"]).items():
                tot[k] += v
        R["policy"]["ttl_%s" % ("inf" if ttl > 1e8 else int(ttl))] = {k: (round(v, 1) if isinstance(v, float) else v) for k, v in tot.items()}
    # ---- across sessions of the run (different trial containers: NOT a legitimate sharing scope)
    first = {}
    X = collections.Counter()
    xs = collections.Counter()
    xcls = collections.Counter()
    order = sorted(relay_all, key=lambda x: x[1]["t"])
    live = collections.defaultdict(list)
    for s, e in order:
        key = e["cmd"]
        others = [p for p in first.get(key, []) if p[0] is not s]
        if others:
            X["calls"] += 1
            xs["calls"] += e["dur"]
            same = any(p[1]["sig"] == e["sig"] for p in others)
            X["same_output"] += same
            X["ro"] += e["ro"] == "ro"
            X["ro_same_output"] += same and e["ro"] == "ro"
            xs["ro_same_output"] += e["dur"] if (same and e["ro"] == "ro") else 0
            sim = any(p[1]["t"] + p[1]["dur"] > e["t"] for p in others)
            X["simultaneous"] += sim
            X["simultaneous_ro_same"] += sim and same and e["ro"] == "ro"
            c = e["kind"] if e["kind"] != "run" else ("run_probe" if PROBE.search(e["cmd"].strip()) else "run_other")
            xcls[c + ("_same" if same else "_diff")] += 1
        first.setdefault(key, []).append((s, e))
    R["across_sessions"] = dict(X)
    R["across_sessions_s"] = {k: round(v, 1) for k, v in xs.items()}
    R["across_sessions_class"] = dict(xcls)
    # same task in several sessions of the job (16-agent jobs run the 8 tasks twice): the containers are still separate
    J["tasks_distinct"] = len(set(s["task"] for s in sessions))
    J["relay"] = R

    # ---- model level
    calls_all = [(s, c) for s in sessions for c in s["calls"]]
    tok.count_many([c["shown"] for _, c in calls_all])
    for _, c in calls_all:
        c["tok"] = tok.n(c["shown"])
    M = collections.OrderedDict(calls=len(calls_all), by_tool=dict(collections.Counter(c["name"] if c["name"] in KNOWN_TOOLS else "(not a tool)" for _, c in calls_all).most_common()))
    M["by_ro"] = dict(collections.Counter(c["ro"] for _, c in calls_all))
    M["run_ro"] = sum(1 for _, c in calls_all if c["name"] == "run" and c["ro"] == "ro")
    M["run_se"] = sum(1 for _, c in calls_all if c["name"] == "run" and c["ro"] == "se")
    toks = [c["tok"] for _, c in calls_all]
    M["shown_tokens_sum"] = sum(toks)
    D = collections.Counter()
    Dt = collections.Counter()
    Ds = collections.Counter()
    for s in sessions:
        seen = {}
        rel = sorted(s["relay"], key=lambda x: x["t"])
        for c in s["calls"]:
            c["exec_s"] = sum(e["dur"] for e in rel if c["t_call"] - 0.05 <= e["t"] <= c["t_res"] + 0.05)
            key = (c["agent"], c["key"])
            if key in seen and c["ro"] != "mem":
                p = seen[key]
                if c["refused"]:
                    tag = "refused_by_runtime"
                else:
                    same = p["full"] == c["full"]
                    compacted = any(p["t_res"] < t <= c["t_call"] for t in s["comp_t"])
                    tag = c["ro"] + ("_same" + ("_after_compaction" if compacted else "_in_view") if same else "_diff")
                D[tag] += 1
                Dt[tag] += c["tok"]
                Ds[tag] += c["exec_s"]
                D["all"] += 1
            if not c["refused"]:
                seen[key] = c
    M["dup_within_session"] = dict(D)
    M["dup_within_session_tokens"] = dict(Dt)
    M["dup_within_session_s"] = {k: round(v, 1) for k, v in Ds.items()}
    firstm = {}
    XM = collections.Counter()
    for s, c in sorted(calls_all, key=lambda x: x[1]["t_call"]):
        if c["ro"] == "mem":
            continue
        others = [p for p in firstm.get(c["key"], []) if p[0] is not s]
        if others:
            same = any(p[1]["full"] == c["full"] for p in others)
            XM["calls"] += 1
            XM["same_output"] += same
            XM["tokens"] += c["tok"]
            XM["tokens_same_output"] += c["tok"] if same else 0
            XM["same_task"] += any(p[0]["task"] == s["task"] for p in others)
        firstm.setdefault(c["key"], []).append((s, c))
    M["across_sessions"] = dict(XM)

    # ---- output-size census (model level, as shown to the model)
    T = collections.OrderedDict(calls=len(toks), p50=pct(toks, 50), p90=pct(toks, 90), p99=pct(toks, 99), max=max(toks or [0]), mean=round(sum(toks) / max(1, len(toks)), 1), sum=sum(toks))
    full_bytes = [len(c["full"]) for _, c in calls_all]
    T["cut_by_6000_byte_limit"] = sum(1 for b in full_bytes if b > 6000)
    T["full_bytes_p50_p90_p99_max"] = [pct(full_bytes, 50), pct(full_bytes, 90), pct(full_bytes, 99), max(full_bytes or [0])]
    T["bytes_hidden_by_cut"] = sum(max(0, b - 6000) for b in full_bytes)
    top = sorted(toks, reverse=True)
    k1 = max(1, len(top) // 100)
    T["top1pct_calls"] = k1
    T["top1pct_share_of_result_tokens"] = round(sum(top[:k1]) / max(1, sum(top)), 4)
    T["top10pct_share_of_result_tokens"] = round(sum(top[:max(1, len(top) // 10)]) / max(1, sum(top)), 4)
    for lim in (512, 1024, 1500):
        big = [t for t in toks if t > lim]
        T["over_%d" % lim] = [len(big), sum(big)]
    T["measured_pf_tool_plus_mem"] = J["pf_tool"] + J["pf_mem"]
    T["share_of_new_prefill"] = round((J["pf_tool"] + J["pf_mem"]) / max(1, J["prompt_new"]), 4)
    T["share_of_all_evaluated_prompt_rows"] = round((J["pf_tool"] + J["pf_mem"]) / max(1, J["prompt_rows_evaluated"]), 4)
    bycls = collections.defaultdict(lambda: [0, 0])
    for _, c in calls_all:
        bycls[c["cls"]][0] += 1
        bycls[c["cls"]][1] += c["tok"]
    T["by_class"] = {k: v for k, v in sorted(bycls.items(), key=lambda kv: -kv[1][1])}
    # a large output followed by a narrowing read of the same target (proxy for "only a part was needed")
    NARROW = re.compile(r"\b(grep|egrep|rg|head|tail|sed\s+-n|awk|cut|wc)\b")
    PATHS = re.compile(r"[\w./+-]*[\w+-]\.[A-Za-z0-9]{1,6}\b|/[\w./+-]{4,}")
    F = collections.Counter()
    for s in sessions:
        cs = s["calls"]
        for i, c in enumerate(cs):
            if c["tok"] <= 1024 or c["ro"] == "mem" or c["name"] in ("write_file", "edit_file"):
                continue
            F["large"] += 1
            F["large_tokens"] += c["tok"]
            target = c["command"] if c["name"] == "run" else c["key"][1].decode("utf-8", "replace")
            paths = set(PATHS.findall(target))
            narrowed = reread = False
            for d in cs[i + 1:i + 9]:
                dt = d["command"] if d["name"] == "run" else d["key"][1].decode("utf-8", "replace")
                hit = any(p in dt for p in paths) if paths else False
                is_narrow = (d["name"] == "run" and NARROW.search(d["command"])) or (d["name"] == "read_file" and b"\n  offset:" in d["key"][1])
                if d["name"] == "run" and c["name"] == "run" and d["command"].startswith(c["command"].split("|")[0].strip()[:60]) and "|" in d["command"] and NARROW.search(d["command"].split("|", 1)[1]):
                    hit, is_narrow = True, True                   # the same command again, piped into a filter
                if hit and is_narrow and d["tok"] < c["tok"] / 2:
                    narrowed = True
                if d["key"] == c["key"]:
                    reread = True
            F["followed_by_narrowing"] += narrowed
            F["same_call_again"] += reread
            F["mem_read_after"] += any(d["name"] == "mem_read" for d in cs[i + 1:i + 9])
        F["cut_results"] += sum(1 for c in cs if len(c["full"]) > 6000)
        F["mem_read_calls"] += sum(1 for c in cs if c["name"] == "mem_read")
    T["large_over_1024"] = dict(F)
    # output by reference, replayed: a result over the threshold is shown as the stub of docs/tool-output-virtualization.md
    # (head, tail, error lines, handle). ARITHMETIC: the trajectory is assumed unchanged, follow-up reads are not charged.
    cand = [c for _, c in calls_all if c["ro"] != "mem" and c["name"] not in ("write_file", "edit_file")]
    for c in cand:
        c["stub"] = make_stub(c["full"], c["addr"])[0]
    tok.count_many([c["stub"] for c in cand if c["tok"] > 1024])
    T["stub_replay"] = {}
    for lim in (1024, 1500, 2048):
        rep = [c for c in cand if c["tok"] > lim and tok.n(c["stub"]) < c["tok"]]
        nf = [c for c in rep if c["name"] != "read_file"]
        T["stub_replay"][str(lim)] = dict(replaced=len(rep), shown_tokens=sum(c["tok"] for c in rep), stub_tokens=sum(tok.n(c["stub"]) for c in rep),
                                          replaced_no_read_file=len(nf), shown_tokens_no_read_file=sum(c["tok"] for c in nf), stub_tokens_no_read_file=sum(tok.n(c["stub"]) for c in nf))
    J["model"] = M
    J["tokens"] = T
    J["_toks"] = toks
    return J

def reread_census(sessions, tok):
    """Repeated reads by the same agent of one session: what a diff / "unchanged" reply could save (ESTIMATED).
    The earlier output counts as still in the context only when no compaction (budget or stall rebuild) lies between
    the two calls; sessions without compaction events in their log are counted as 'unknown'."""
    NOTE = 20                                              # tokens of a one-line "unchanged since #N" reply
    F = collections.Counter()
    diffs = []
    for s in sessions:
        known = "events" in s["ses"]
        seen, paths = {}, collections.Counter()
        for c in s["calls"]:
            is_file = c["name"] == "read_file"
            if not (is_file or (c["name"] == "run" and c["ro"] == "ro")) or c["kind"] == "error":
                continue
            grp = "file" if is_file else "run_ro"
            F[grp + "_reads"] += 1
            F[grp + "_read_tokens"] += c["tok"]
            if is_file:
                m = re.search(rb"\n  path: ([^\n]*)", c["key"][1])
                pk = (c["agent"], m.group(1) if m else b"")
                F["file_same_path_any_range"] += paths[pk] > 0
                paths[pk] += 1
            key = (c["agent"], c["key"])
            p = seen.get(key)
            seen[key] = c
            if not p:
                continue
            same = p["full"] == c["full"]
            gone = any(p["t_res"] < t <= c["t_call"] for t in s["comp_t"])
            where = "unknown" if not known else ("gone" if gone else "in_context")
            tag = grp + ("_identical_" if same else "_changed_") + where
            F[grp + "_repeats"] += 1
            F[grp + "_repeat_tokens"] += c["tok"]
            F[tag] += 1
            F[tag + "_tokens"] += c["tok"]
            if where != "gone":                              # 'unknown' is an upper bound only
                if same:
                    F[grp + "_saved_" + where] += max(0, c["tok"] - NOTE)
                elif len(p["full"]) <= 6000:                 # the earlier text was shown whole: a diff refers to text in view
                    d = "\n".join(difflib.unified_diff(p["full"].decode("utf-8", "replace").split("\n"), c["full"].decode("utf-8", "replace").split("\n"), lineterm="", n=1)).encode()
                    diffs.append((grp, where, c["tok"], d))
                else:
                    F[grp + "_changed_earlier_was_cut"] += 1
    tok.count_many([d[3] for d in diffs])
    for grp, where, t, d in diffs:
        F[grp + "_saved_" + where] += max(0, t - min(t, tok.n(d) + NOTE))
        F[grp + "_diff_smaller"] += tok.n(d) + NOTE < t
    return dict(F)


def siblings(job, sessions):
    """Branches of ONE session (thought forks): each has a copy of the workspace in the same container (or a sandbox)."""
    S = collections.Counter()
    sec = collections.Counter()
    for s in sessions:
        rel = sorted(s["relay"], key=lambda x: x["t"])
        if not any(e["branch"] for e in rel):
            continue
        S["sessions_with_forks"] += 1
        epoch, in_create, seen, dirty_branch, dirty_any = 0, False, {}, set(), False
        for e in rel:
            creating = (e["kind"] == "branch_mgmt" and e["cmd"].startswith("rm -rf") and " cp -a " in e["cmd"]) or (e["kind"] == "sandbox_op" and e.get("cmd") == "" and False)
            is_create = (e["kind"] == "branch_mgmt" and "cp -a" in e["cmd"] and "mkdir -p" in e["cmd"])
            if is_create or (e["kind"] == "sandbox_op"):
                if not in_create:
                    epoch += 1
                    seen, dirty_branch, dirty_any = {}, set(), False
                    S["forks"] += 1 if is_create else 0
                in_create = True
                continue
            in_create = False
            if not e["branch"]:
                continue
            S["branch_calls"] += 1
            sec["branch_calls"] += e["dur"]
            S["branch_ro"] += e["ro"] == "ro"
            norm = e["cmd"]
            if e["bdir"]:
                norm = norm.replace(e["bdir"], "$B")
            headn = e["head"].replace(e["bdir"], "$B") if e["bdir"] else e["head"]
            sig = (e["exit"], hashlib.md5(headn.encode("utf-8", "replace")).hexdigest(), e["nbytes"] - e["head"].count(e["bdir"]) * len(e["bdir"]) if e["bdir"] else e["nbytes"])
            key = (epoch, norm)
            prev = [p for p in seen.get(key, []) if p["branch"] != e["branch"]]
            if prev:
                same = any(p["sig"][:2] == sig[:2] for p in prev)
                clean_b = e["branch"] not in dirty_branch and any(p["sig"][:2] == sig[:2] and p["clean"] for p in prev)
                S["sibling_dup"] += 1
                sec["sibling_dup"] += e["dur"]
                S["sibling_dup_same_output"] += same
                if e["ro"] == "ro":
                    S["sibling_dup_ro"] += 1
                    S["sibling_dup_ro_same"] += same
                    sec["sibling_dup_ro_same"] += e["dur"] if same else 0
                    S["sibling_dup_ro_same_bytes"] += min(e["nbytes"], 6060) if same else 0
                    if same and clean_b:
                        S["sibling_dup_ro_same_branch_clean"] += 1
                        sec["sibling_dup_ro_same_branch_clean"] += e["dur"]
                    if same and not dirty_any:
                        S["sibling_dup_ro_same_container_clean"] += 1
                        sec["sibling_dup_ro_same_container_clean"] += e["dur"]
                    S["sibling_dup_ro_simultaneous"] += any(p["t"] + p["dur"] > e["t"] for p in prev)
                    S["internal_" + e["kind"]] += e["kind"] != "run"
            seen.setdefault(key, []).append(dict(branch=e["branch"], sig=sig, t=e["t"], dur=e["dur"], clean=e["branch"] not in dirty_branch))
            if e["ro"] != "ro":
                dirty_branch.add(e["branch"])
                dirty_any = True
    out = dict(S)
    out["seconds"] = {k: round(v, 1) for k, v in sec.items()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs", nargs="+")
    ap.add_argument("--set", required=True)
    ap.add_argument("--tokenizer", default="")
    ap.add_argument("--model", default="")
    ap.add_argument("--out", default="results/tool-dedup")
    a = ap.parse_args()
    tok = Tok(a.tokenizer, a.model)
    out = collections.OrderedDict(set=a.set, tokenizer="exact (native_tokenize, CPU)" if tok.exact else "ESTIMATED: bytes / 3.0", jobs=[])
    all_toks = []
    for job in a.jobs:
        sessions = load_job(job)
        if not sessions:
            continue
        J = census(job, sessions, tok)
        J["siblings"] = siblings(job, sessions)
        J["rereads_diff"] = reread_census(sessions, tok)
        all_toks += J.pop("_toks")
        out["jobs"].append(J)
        print(J["job"], "sessions", J["sessions"], "relay", J["relay"]["entries"], "model calls", J["model"]["calls"], file=sys.stderr)
    top = sorted(all_toks, reverse=True)
    k1 = max(1, len(top) // 100)
    out["tokens_all"] = dict(calls=len(top), p50=pct(top, 50), p90=pct(top, 90), p99=pct(top, 99), max=top[0] if top else 0, mean=round(sum(top) / max(1, len(top)), 1), sum=sum(top),
                             top1pct_share=round(sum(top[:k1]) / max(1, sum(top)), 4), top10pct_share=round(sum(top[:max(1, len(top) // 10)]) / max(1, sum(top)), 4),
                             hist={"0-128": sum(1 for t in top if t <= 128), "129-512": sum(1 for t in top if 128 < t <= 512), "513-1024": sum(1 for t in top if 512 < t <= 1024),
                                   "1025-2048": sum(1 for t in top if 1024 < t <= 2048), ">2048": sum(1 for t in top if t > 2048)},
                             hist_tokens={"0-128": sum(t for t in top if t <= 128), "129-512": sum(t for t in top if 128 < t <= 512), "513-1024": sum(t for t in top if 512 < t <= 1024),
                                          "1025-2048": sum(t for t in top if 1024 < t <= 2048), ">2048": sum(t for t in top if t > 2048)})
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, a.set + ".census.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", os.path.join(a.out, a.set + ".census.json"))


if __name__ == "__main__":
    main()
