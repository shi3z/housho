#!/usr/bin/env python3
"""Tool output in the context: baseline per call, and a log replay of "tool output virtualization".

Reads finished jobs (serve/s*/memory/segments.log holds the complete result of every tool call; serve/ledger/
s*.turns.jsonl holds the measured prompt tokens of every turn) and

  1. re-applies the runtime's truncation (agent.cpp cut(): 2/3 head + 1/3 tail of tool_output_chars = 6,000 bytes,
     plus the archive note) to every stored result, tokenizes what was shown with the runtime's own tokenizer
     (tests/native_tokenize.cpp, CPU) and checks the rebuilt turn prompt against the ledger's measured `prompt`;
  2. replays policies: a result of more than T tokens is replaced by a stub (exit status, bytes, lines, lines that
     match a fixed list of error patterns, head and tail, the archive address);
  3. estimates from the log how often the model later used text that the stub would have hidden.

Status of the numbers: per-turn `prompt` and the session counters are MEASURED; per-call tokens are RECONSTRUCTED
(exact text, exact tokenizer, validated per turn); everything under "replay" is ARITHMETIC. Nothing here runs a model.

  scripts/tool_output_replay.py [root] [--jobs a,b] [--out dir] [--model m.gguf] [--tokenizer bin]
"""
import argparse
import collections
import csv
import glob
import json
import os
import re
import struct
import subprocess
import sys
import tempfile

KINDS = ["user", "assistant", "tool_call", "tool_result", "plan", "decision", "file_change", "error", "test_result", "agent_message", "note", "mem_view"]
HDR = struct.Struct("<IBiiQdI")
RESULT_KINDS = {"tool_result", "file_change", "error", "test_result", "mem_view"}
TOOL_OUTPUT_CHARS = 6000          # AgentConfig::tool_output_chars (serve.cpp default)
DIGEST_RESULT_CHARS = 1500        # Agent::digest(): a result in a rebuilt context
DIGEST_BUDGET_CHARS = 9000        # keep_recent (3,000 tokens) * 3
SEP = b"<|endoftext|>"
PREFILL_MS = 1.3                  # per evaluated prompt token (measured under load, given)

# ---- the stub (the format proposed in docs/tool-output-virtualization.md) ----
HEAD_LINES, TAIL_LINES, LINE_BYTES = 10, 15, 160
HEAD_BYTES, TAIL_BYTES, ERR_LINES, ERR_BYTES = 600, 900, 8, 600
ERR_RE = re.compile(
    rb"(?i)\b(error|fatal|fail(ed|ure|s)?|exception|traceback|panic(ked)?|segmentation fault|core dumped|undefined reference|"
    rb"no such file|not found|permission denied|cannot|unable to|denied|warning|assert(ion)?(error)?|killed|timed? ?out)\b"
    rb"|^E\s|^make.*\*\*\*|^\s*\^+\s*$")


def cut(s, n):
    """agent.cpp cut(): bytes, as std::string."""
    if len(s) <= n:
        return s
    return s[:n * 2 // 3] + b"\n[... " + str(len(s) - n).encode() + b" characters omitted ...]\n" + s[len(s) - n // 3:]


def shown_today(out, addr):
    if len(out) > TOOL_OUTPUT_CHARS:
        return cut(out, TOOL_OUTPUT_CHARS) + b"\n[full output archived at #" + str(addr).encode() + b"]"
    return out


def clip_lines(lines, max_bytes, from_end=False):
    out, used = [], 0
    for ln in (reversed(lines) if from_end else lines):
        ln = ln[:LINE_BYTES] + (b" ..." if len(ln) > LINE_BYTES else b"")
        if used + len(ln) + 1 > max_bytes and out:
            break
        out.append(ln[:max_bytes])
        used += len(ln) + 1
    return list(reversed(out)) if from_end else out


def make_stub(out, addr):
    """Returns (stub bytes, set of line indices the stub shows)."""
    status, body = b"", out
    if out.startswith(b"exit status "):
        nl = out.find(b"\n")
        status, body = (out, b"") if nl < 0 else (out[:nl], out[nl + 1:])
    lines = body.split(b"\n")
    if lines and lines[-1] == b"":
        lines.pop()
    n = len(lines)
    head = clip_lines(lines[:HEAD_LINES], HEAD_BYTES)
    tail = clip_lines(lines[max(len(head), n - TAIL_LINES):], TAIL_BYTES, from_end=True)
    shown = set(range(len(head))) | set(range(n - len(tail), n))
    errs, used, total_err = [], 0, 0
    for i, ln in enumerate(lines):
        if i in shown or not ERR_RE.search(ln):
            continue
        total_err += 1
        e = str(i + 1).encode() + b": " + ln[:LINE_BYTES]
        if len(errs) < ERR_LINES and used + len(e) < ERR_BYTES:
            errs.append(e)
            used += len(e) + 1
            shown.add(i)
    s = (status + b"\n" if status else b"")
    s += b"[output kept outside the context: %d bytes, %d lines, ref #%d. Below: lines 1-%d, %d of %d other lines that look like errors or warnings, lines %d-%d. " \
         b"out_read(ref, line, count) shows a range, out_search(ref, text) finds lines.]\n" % (len(body), n, addr, len(head), len(errs), total_err, n - len(tail) + 1, n)
    s += b"\n".join(head)
    if errs:
        s += b"\n[errors/warnings, line: text]\n" + b"\n".join(errs)
    s += b"\n[...]\n" + b"\n".join(tail)
    return s, shown, lines


# ---- tokenizer ----
class Tok:
    def __init__(self, binary, model):
        self.binary, self.model, self.cache = binary, model, {}
        self.exact = bool(binary and model and os.path.exists(binary) and os.path.exists(model))
        self.sep_id = None

    def _run(self, blob):
        with tempfile.NamedTemporaryFile(suffix=".txt") as f:
            f.write(blob)
            f.flush()
            r = subprocess.run([self.binary, self.model, f.name, "--special"], capture_output=True, check=True)
        return [int(x) for x in r.stdout.split()]

    def count_many(self, texts):
        todo = [t for t in dict.fromkeys(texts) if t not in self.cache]
        if not self.exact:
            for t in todo:
                self.cache[t] = int(round(len(t) / 2.9))     # fallback: bytes per token of tool output in these logs (ESTIMATED)
            return
        if self.sep_id is None:
            self.sep_id = self._run(SEP)[0]
        for i in range(0, len(todo), 4000):
            part = todo[i:i + 4000]
            ids = self._run(SEP.join(t.replace(SEP, b"<|endoftext |>") for t in part))
            n, counts = 0, []
            for x in ids:
                if x == self.sep_id:
                    counts.append(n)
                    n = 0
                else:
                    n += 1
            counts.append(n)
            assert len(counts) == len(part), (len(counts), len(part))
            for t, c in zip(part, counts):
                self.cache[t] = c

    def n(self, text):
        if text not in self.cache:
            self.count_many([text])
        return self.cache[text]


# ---- data ----
def read_segments(path):
    data = open(path, "rb").read()
    off, out = 0, []
    while off + HDR.size <= len(data):
        magic, kind, agent, task, cause, t, n = HDR.unpack_from(data, off)
        if magic != 0x47455348 or off + HDR.size + n > len(data):
            break
        out.append(dict(addr=len(out) + 1, kind=KINDS[kind], agent=agent, cause=cause, time=t, text=data[off + HDR.size: off + HDR.size + n]))
        off += HDR.size + n
    return out


INSTALL = re.compile(r"\b(apt(-get)?\s+(-\S+\s+)*(install|update|upgrade)|pip3?\s+(-\S+\s+)*(install|download)|npm\s+(install|i|ci)\b|yarn\s+(add|install)|conda\s+install|opam\s+install|cargo\s+install|gem\s+install|go\s+(get|install)|dpkg\s+-i|apk\s+add|uv\s+(pip|add|sync))")
TEST = re.compile(r"\b(pytest|py\.test|unittest|ctest|tox|make\s+(-\S+\s+)*(test|check)|cargo\s+test|go\s+test|npm\s+(run\s+)?test|dune\s+(test|runtest)|runtest|run_tests?|tests?/\S+|test_\w+|\w+_test\b|\./test\S*)")
BUILD = re.compile(r"\b(make\b|cmake|gcc|g\+\+|clang|cc\s|ld\s|cargo\s+(build|check|run)|go\s+build|\./configure|ninja|dune\s+build|ocamlfind|ocamlopt|ocamlc|javac|mvn|gradle|tsc\b|rustc|python3?\s+setup\.py)")
FIND = re.compile(r"^\s*(ls|ll|find|grep|egrep|rg|tree|which|whereis|wc|du|stat|file|locate|type|pwd|df)\b")
READ = re.compile(r"^\s*(cat|head|tail|sed\s+-n|less|more|nl|xxd|hexdump|od|strings|awk|cut|sort|diff|git\s+(diff|show|log|status))\b")


def classify(name, command):
    if name.startswith("mem_") or name.startswith("exp_"):
        return "memory tool"
    if name == "read_file":
        return "file read"
    if name == "list_dir":
        return "ls/grep/find"
    if name in ("write_file", "edit_file", "delete_file"):
        return "file write"
    if name != "run":
        return "other"
    c = re.sub(r"^\s*(cd\s+\S+\s*(&&|;)\s*|timeout\s+(-\S+\s+)*\d+\s+|sudo\s+|time\s+)+", "", command)
    if INSTALL.search(c):
        return "package install"
    if TEST.search(c):
        return "test run"
    if BUILD.search(c):
        return "build"
    if FIND.search(c):
        return "ls/grep/find"
    if READ.search(c):
        return "file read"
    return "other"


DISTINCT = re.compile(rb"[A-Za-z0-9_./:+-]{6,}")


def distinctive(text):
    """Strings a later command would have to copy: identifiers, paths, numbers; not plain words."""
    out = set()
    for m in DISTINCT.findall(text):
        m = m.strip(b".:+-/")
        if len(m) < 6:
            continue
        if len(m) >= 12 or re.search(rb"[0-9_/.]", m) or (re.search(rb"[a-z]", m) and re.search(rb"[A-Z]", m[1:])):
            out.add(m)
    return out


def load_session(job, sid, tok):
    base = os.path.join(job, "serve", sid)
    ses = json.load(open(os.path.join(base, "session.json")))
    segs = read_segments(os.path.join(base, "memory", "segments.log"))
    turns = [json.loads(l) for l in open(os.path.join(job, "serve", "ledger", sid + ".turns.jsonl")) if l.strip()]
    by_addr = {s["addr"]: s for s in segs}
    # assistant segment -> turn of the ledger (both carry the time since the session started)
    asst = [s for s in segs if s["kind"] == "assistant"]
    t0 = segs[0]["time"] if segs else 0
    j, amap = 0, {}
    for a in asst:
        while j + 1 < len(turns) and abs(turns[j + 1]["t_s"] - (a["time"] - t0)) <= abs(turns[j]["t_s"] - (a["time"] - t0)):
            j += 1
        if j < len(turns):
            amap[a["addr"]] = j
            j += 1
    calls, per_turn = [], collections.defaultdict(list)
    for s in segs:
        if s["kind"] not in RESULT_KINDS or s["cause"] not in by_addr or by_addr[s["cause"]]["kind"] != "tool_call":
            continue
        call = by_addr[s["cause"]]
        a = by_addr.get(call["cause"])
        name = call["text"].split(b"\n", 1)[0].decode("utf-8", "replace")
        m = re.search(rb"\n  command: (.*)", call["text"], re.S)
        command = m.group(1).decode("utf-8", "replace") if m else ""
        out = s["text"]
        if name == "write_file" and s["kind"] == "file_change":
            nl = out.find(b"\n")
            out = out[:nl] + b" (" + str(len(out) - nl - 1).encode() + b" bytes)"        # what write_file returned
        c = dict(job=os.path.basename(job), session=sid, task=ses["options"].get("task_id", ""), addr=s["addr"], asst=a["addr"] if a else 0,
                 turn=amap.get(a["addr"]) if a else None, name=name, command=command, kind=s["kind"], full=out, shown=shown_today(out, s["addr"]),
                 type=classify(name, command))
        c["stub"], c["stub_lines"], c["lines"] = make_stub(out, s["addr"])
        calls.append(c)
        if c["turn"] is not None:
            per_turn[c["turn"]].append(c)
    return dict(job=os.path.basename(job), sid=sid, ses=ses, segs=segs, turns=turns, calls=calls, per_turn=per_turn, amap=amap, by_addr=by_addr)


def wrap(c, text):
    return b"\n<tool_response>\n" + text + b"\n</tool_response>"


def turn_prompt(S, k, key="shown"):
    """The prompt of turn k+1 as the runtime builds it from the results of turn k's calls (agent.cpp, pending)."""
    sep = b"\n" if S["turns"][k]["stop"] == "eog" else b"<|im_end|>\n"
    return sep + b"<|im_start|>user" + b"".join(wrap(c, c[key]) for c in S["per_turn"][k]) + b"<|im_end|>\n<|im_start|>assistant\n<think>\n"


def pct(v, q):
    if not v:
        return 0
    v = sorted(v)
    return v[min(len(v) - 1, int(round(q * (len(v) - 1))))]


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?", default=os.path.join(here, "..", "results", "official_benchmarks", "dev_load_switches"))
    ap.add_argument("--jobs", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--model", default=os.environ.get("HOUSHO_MODEL", os.path.expanduser("~/models/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf")))
    ap.add_argument("--tokenizer", default=os.path.join(here, "..", "build-native", "native_tokenize"))
    ap.add_argument("--thresholds", default="1024,2048,4096,512,256")
    ap.add_argument("--read-tokens", type=int, default=512)
    ap.add_argument("--read-generated", type=int, default=60)
    a = ap.parse_args()
    root = os.path.abspath(a.root)
    out_dir = a.out or os.path.join(root, "_analysis")
    jobs = [os.path.join(root, j) for j in a.jobs.split(",") if j] or sorted(
        j for j in glob.glob(os.path.join(root, "*")) if os.path.exists(os.path.join(j, "summary.json")) and os.path.isdir(os.path.join(j, "serve")))
    tok = Tok(a.tokenizer, a.model)
    thresholds = [int(x) for x in a.thresholds.split(",")]

    sessions = []
    for job in jobs:
        for p in sorted(glob.glob(os.path.join(job, "serve", "s*", "session.json"))):
            sid = os.path.basename(os.path.dirname(p))
            if os.path.exists(os.path.join(job, "serve", sid, "memory", "segments.log")) and os.path.exists(os.path.join(job, "serve", "ledger", sid + ".turns.jsonl")):
                sessions.append(load_session(job, sid, tok))
    calls = [c for S in sessions for c in S["calls"]]

    # one tokenizer run for everything
    texts = []
    for c in calls:
        texts += [c["full"], c["shown"], c["stub"], wrap(c, c["shown"]), wrap(c, c["stub"]), cut(c["full"], DIGEST_RESULT_CHARS), cut(c["stub"], DIGEST_RESULT_CHARS)]
    for S in sessions:
        for k in S["per_turn"]:
            texts.append(turn_prompt(S, k))
    tok.count_many(texts)

    # ---- 1. validation against the ledger, and where each result was evaluated ----
    # The measured prompt of a turn also holds the closing of the think block when the runtime forced it in that turn
    # (think_budget): a constant number of tokens, taken here as the most frequent positive difference.
    resid = collections.Counter()
    for S in sessions:
        for k in S["per_turn"]:
            if k + 1 < len(S["turns"]):
                resid[S["turns"][k + 1]["prompt"] - tok.n(turn_prompt(S, k))] += 1
    forced = max((d for d in resid if d > 0), key=lambda d: resid[d], default=0)
    bare = tok.n(b"<|im_start|>assistant\n<think>\n")             # the prompt of a turn that follows a rebuild
    val = dict(turns=0, exact=0, exact_forced=0, within2=0, compaction_turns=0, last_turns=0, abs_err=[], measured=0, rebuilt=0, forced_tokens=0)
    for S in sessions:
        for k, cs in S["per_turn"].items():
            if k + 1 >= len(S["turns"]):
                for c in cs:
                    c["where"] = "never evaluated (session ended)"
                val["last_turns"] += 1
                continue
            meas, reb = S["turns"][k + 1]["prompt"], tok.n(turn_prompt(S, k))
            if meas in (bare, bare + forced) and meas not in (reb, reb + forced):
                # the context was rebuilt before the next turn: the results entered it as digest lines of the rebuild
                for c in cs:
                    c["where"] = "compaction digest"
                val["compaction_turns"] += 1
                continue
            for c in cs:
                c["where"] = "new prefill"
            f = forced if meas == reb + forced else 0
            val["turns"] += 1
            val["exact"] += meas == reb
            val["exact_forced"] += meas == reb + forced and forced > 0
            val["within2"] += abs(meas - f - reb) <= 2
            val["abs_err"].append(abs(meas - f - reb))
            val["measured"] += meas
            val["rebuilt"] += reb
            val["forced_tokens"] += f
    for c in calls:
        c.setdefault("where", "unmatched turn")
        c["tok_full"], c["tok_shown"], c["tok_stub"] = tok.n(c["full"]), tok.n(wrap(c, c["shown"])), tok.n(wrap(c, c["stub"]))
    new = [c for c in calls if c["where"] == "new prefill"]

    # ---- 2. baseline ----
    def dist(v):
        return dict(n=len(v), p50=pct(v, .5), p90=pct(v, .9), p99=pct(v, .99), max=max(v) if v else 0, mean=round(sum(v) / max(1, len(v)), 1), sum=sum(v))

    tool_new = [c for c in new if c["type"] != "memory tool"]
    total_new = sum(c["tok_shown"] for c in new)
    classes = [(0, 128), (129, 512), (513, 1024), (1025, 2048), (2049, 4096), (4097, 10 ** 9)]
    by_class = []
    for lo, hi in classes:
        v = [c["tok_shown"] for c in new if lo <= c["tok_shown"] <= hi]
        by_class.append(dict(tokens=f"{lo}-{hi}" if hi < 10 ** 9 else f">{lo - 1}", calls=len(v), call_share=round(len(v) / max(1, len(new)), 4), tokens_sum=sum(v),
                             token_share=round(sum(v) / max(1, total_new), 4)))
    by_type = []
    for t in sorted({c["type"] for c in new}):
        v = [c["tok_shown"] for c in new if c["type"] == t]
        by_type.append(dict(type=t, calls=len(v), tokens_sum=sum(v), token_share=round(sum(v) / max(1, total_new), 4), p50=pct(v, .5), p90=pct(v, .9), max=max(v)))
    by_type.sort(key=lambda r: -r["tokens_sum"])
    bytes_shown = sum(len(c["shown"]) for c in new)
    measured = dict(pf_tool=0, pf_mem=0, prefill_evaluated=0, generated=0, compact_evaluated=0, compactions=0, stalls=0, turns=0, gpu_busy_s=0.0, sessions=len(sessions))
    for S in sessions:
        r = S["ses"]["result"]
        measured["pf_tool"] += r.get("pf_tool", 0)
        measured["pf_mem"] += r.get("pf_mem", 0)
        measured["compact_evaluated"] += r.get("compact_evaluated", 0)
        measured["compactions"] += r.get("compactions", 0)
        measured["stalls"] += r.get("stalls", 0)
        measured["generated"] += r.get("generated_tokens", 0)
        measured["prefill_evaluated"] += r.get("lead_prompt_tokens", 0) - r.get("lead_cached_tokens", 0)
        measured["turns"] += len(S["turns"])
    for job in jobs:
        measured["gpu_busy_s"] += json.load(open(os.path.join(job, "summary.json"))).get("useful_throughput", {}).get("gpu_busy_s", 0)
    ms_gen = (measured["gpu_busy_s"] * 1000 - PREFILL_MS * measured["prefill_evaluated"]) / max(1, measured["generated"])
    cut_today = [c for c in calls if len(c["full"]) > TOOL_OUTPUT_CHARS]
    # follow-ups today: mem_read of a result that had been cut
    cut_addrs = {(c["job"], c["session"], c["addr"]) for c in cut_today}
    mem_reads = [c for c in calls if c["name"] == "mem_read"]
    mem_turn_gen = [S["turns"][k]["generated"] for S in sessions for k, cs in S["per_turn"].items() if cs and all(c["name"] in ("mem_read", "mem_search") for c in cs)]
    turn_gen_p50 = pct(mem_turn_gen, .5)
    mem_read_of_cut = 0
    for S in sessions:
        for s in S["segs"]:
            if s["kind"] == "tool_call" and s["text"].startswith(b"mem_read"):
                m = re.search(rb"addr: (\d+)", s["text"])
                mem_read_of_cut += bool(m and (S["job"], S["sid"], int(m.group(1))) in cut_addrs)
    baseline = dict(
        calls_total=len(calls), calls_new_prefill=len(new), calls_in_compaction_digest=sum(c["where"] == "compaction digest" for c in calls),
        calls_never_evaluated=sum(c["where"].startswith("never") for c in calls), calls_unmatched=sum(c["where"] == "unmatched turn" for c in calls),
        per_call_tokens_all=dist([c["tok_shown"] for c in new]), per_call_tokens_tools=dist([c["tok_shown"] for c in tool_new]),
        per_call_tokens_full_output=dist([c["tok_full"] for c in new]), bytes_per_token_shown=round(bytes_shown / max(1, total_new), 3),
        by_size_class=by_class, by_command_type=by_type, cut_by_runtime_today=len(cut_today), harness_cap_200000_hit=sum(len(c["full"]) >= 199000 for c in calls),
        mem_read_calls=len(mem_reads), mem_read_of_cut_output=mem_read_of_cut, ms_per_generated_token_derived=round(ms_gen, 2),
        memory_lookup_turns=len(mem_turn_gen), memory_lookup_turn_generated_p50=turn_gen_p50, turn_generated_p50=pct([t["generated"] for S in sessions for t in S["turns"]], .5))
    validation = dict(turns_compared=val["turns"], exact=val["exact"], exact_plus_forced_think_close=val["exact_forced"], forced_think_close_tokens=forced,
                      forced_tokens_sum=val["forced_tokens"], within_2_tokens=val["within2"], mean_abs_error=round(sum(val["abs_err"]) / max(1, val["turns"]), 2),
                      max_abs_error=max(val["abs_err"] or [0]), measured_prompt_sum=val["measured"], rebuilt_prompt_sum=val["rebuilt"],
                      compaction_turns_detected=val["compaction_turns"], compactions_counter=measured["compactions"],
                      reconstructed_results_new_prefill=total_new, measured_pf_tool_plus_pf_mem=measured["pf_tool"] + measured["pf_mem"],
                      tokenizer="native_tokenize (the runtime's tokenizer)" if tok.exact else "FALLBACK bytes/2.9 (ESTIMATED)")

    # ---- 3. replay ----
    # hidden-content use: a later command of the model contains a distinctive string that only the hidden lines held
    by_session = collections.defaultdict(list)
    for c in calls:
        by_session[(c["job"], c["session"])].append(c)
    smap = {(S["job"], S["sid"]): S for S in sessions}

    def hidden_use(c):
        S = smap[(c["job"], c["session"])]
        hidden = b"\n".join(ln for i, ln in enumerate(c["lines"]) if i not in c["stub_lines"])
        cand = distinctive(hidden) - distinctive(c["stub"])
        if not cand:
            return None
        seen = b""                                        # everything else the model had in front of it before the call
        for s in S["segs"]:
            if s["addr"] >= c["addr"]:
                break
            if s["kind"] in ("user", "assistant"):
                seen += s["text"] + b"\n"
        for o in by_session[(c["job"], c["session"])]:
            if o["addr"] < c["addr"]:
                seen += o["shown"] + b"\n"
        cand = {x for x in cand if x not in seen}
        first, later_shown = None, b""
        nth = 0
        for s in S["segs"]:
            if s["addr"] <= c["addr"]:
                continue
            if s["kind"] in RESULT_KINDS and s["addr"] != c["addr"]:
                later_shown += s["text"][:TOOL_OUTPUT_CHARS] + b"\n"       # the string may have come from a later result instead
            if s["kind"] == "assistant":
                nth += 1
                hit = [x for x in cand if x in s["text"] and x not in later_shown]
                if hit:
                    first = (nth, hit[0].decode("utf-8", "replace"))
                    break
        return first

    replay = []
    use_cache = {}
    for scope, T in [(sc, t) for sc in ("all tools", "without file reads") for t in thresholds]:
        skip = ("memory tool", "file write") + (("file read",) if scope != "all tools" else ())
        virt = [c for c in new if c["type"] not in skip and c["tok_full"] > T and c["tok_stub"] < c["tok_shown"]]
        saved = sum(c["tok_shown"] - c["tok_stub"] for c in virt)
        for c in virt:
            if id(c) not in use_cache:
                use_cache[id(c)] = hidden_use(c)
        uses = [(c, use_cache[id(c)]) for c in virt]
        used_any = sum(1 for _, u in uses if u)
        used_2 = sum(1 for _, u in uses if u and u[0] <= 2)
        # digest lines of the same results in rebuilt contexts (results that reached the context only through a compaction)
        dig = [c for c in calls if c["where"] == "compaction digest" and c["type"] not in skip and c["tok_full"] > T]
        dig_today = sum(tok.n(cut(c["full"], DIGEST_RESULT_CHARS)) for c in dig)
        dig_stub = sum(min(tok.n(cut(c["stub"], DIGEST_RESULT_CHARS)), tok.n(cut(c["full"], DIGEST_RESULT_CHARS))) for c in dig)
        # fewer tokens per turn -> the budget is reached later -> fewer budget-triggered rebuilds (proportional rule)
        growth = val["measured"] + measured["generated"]
        budget_compactions = max(0, measured["compactions"] - measured["stalls"])
        per_compaction = measured["compact_evaluated"] / max(1, measured["compactions"])
        rep_saved = budget_compactions * saved / max(1, growth) * per_compaction
        by_type_saved, by_type_n, by_type_use = collections.Counter(), collections.Counter(), collections.Counter()
        for c, u in uses:
            by_type_saved[c["type"]] += c["tok_shown"] - c["tok_stub"]
            by_type_n[c["type"]] += 1
            by_type_use[c["type"]] += bool(u)
        row = dict(scope=scope, threshold=T, virtualized_calls=len(virt), share_of_calls=round(len(virt) / max(1, len(new)), 4), stub_tokens=dist([c["tok_stub"] for c in virt]),
                   new_prefill_saved=saved, saved_share_of_result_prefill=round(saved / max(1, total_new), 4),
                   saved_share_of_all_evaluated_prefill=round(saved / max(1, measured["prefill_evaluated"]), 4),
                   saved_by_type={k: dict(calls=by_type_n[k], saved=v, hidden_text_used=by_type_use[k]) for k, v in by_type_saved.most_common()},
                   digest=dict(results_over_threshold_that_entered_by_digest=len(dig), digest_tokens_today=dig_today, digest_tokens_with_stub=dig_stub),
                   repeated_prefill_saved_by_fewer_rebuilds=round(rep_saved), hidden_use=dict(any_later_command=used_any, within_2_turns=used_2,
                   rate_any=round(used_any / max(1, len(virt)), 3), examples=[dict(task=c["task"], cmd=(c["command"] or c["name"])[:80], turns_later=u[0], string=u[1]) for c, u in uses if u][:6]),
                   net=[])
        log_rate = used_any / max(1, len(virt))
        for label, rate, g in [("log estimate", log_rate, a.read_generated), ("0 %", 0.0, a.read_generated), ("25 %", 0.25, a.read_generated), ("50 %", 0.5, a.read_generated),
                               ("100 %", 1.0, a.read_generated), (f"50 %, a whole turn ({turn_gen_p50} generated)", 0.5, turn_gen_p50)]:
            n = rate * len(virt)
            net_pf = saved - n * (a.read_tokens + 20)
            gen = n * g
            row["net"].append(dict(follow_up=label, reads=round(n, 1), net_new_prefill_saved=round(net_pf), net_share_of_result_prefill=round(net_pf / max(1, total_new), 4),
                                   generated_added=round(gen), gpu_s_saved=round((net_pf * PREFILL_MS - gen * ms_gen) / 1000, 1),
                                   gpu_share=round((net_pf * PREFILL_MS - gen * ms_gen) / 1000 / max(1e-9, measured["gpu_busy_s"]), 5)))
        replay.append(row)

    # control: the existing cut made harder (tool_output_chars), no stub and no new tool
    harder = []
    for chars in (3000, 1500):
        alt = {id(c): wrap(c, cut(c["full"], chars) + (b"\n[full output archived at #%d]" % c["addr"] if len(c["full"]) > chars else b"")) for c in new if c["type"] != "file write"}
        tok.count_many(list(alt.values()))
        sv = sum(c["tok_shown"] - tok.n(alt[id(c)]) for c in new if id(c) in alt)
        harder.append(dict(tool_output_chars=chars, calls_cut=sum(len(c["full"]) > chars for c in new if id(c) in alt), new_prefill_saved=sv,
                           saved_share_of_result_prefill=round(sv / max(1, total_new), 4), saved_share_of_all_evaluated_prefill=round(sv / max(1, measured["prefill_evaluated"]), 4)))

    res = dict(harder_cut=harder, jobs=[os.path.basename(j) for j in jobs], status=dict(measured="per-turn prompt, session counters (pf_tool, compact_evaluated, ...)",
               reconstructed="per-call tokens: stored full result, the runtime's truncation re-applied, the runtime's tokenizer",
               arithmetic="everything under replay"), measured=measured, validation=validation, baseline=baseline,
               stub=dict(head_lines=HEAD_LINES, tail_lines=TAIL_LINES, line_bytes=LINE_BYTES, head_bytes=HEAD_BYTES, tail_bytes=TAIL_BYTES, error_lines=ERR_LINES,
                         error_regex=ERR_RE.pattern.decode()), follow_up_cost=dict(read_tokens=a.read_tokens, wrapper_tokens=20, generated=a.read_generated, prefill_ms=PREFILL_MS,
                                                                                 generated_ms=round(ms_gen, 2)), replay=replay)
    os.makedirs(out_dir, exist_ok=True)
    json.dump(res, open(os.path.join(out_dir, "tool_output_replay.json"), "w"), indent=1)
    with open(os.path.join(out_dir, "tool_output_calls.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["job", "session", "task", "addr", "turn", "tool", "type", "where", "full_bytes", "full_lines", "full_tokens", "shown_bytes", "shown_tokens", "stub_tokens", "command"])
        for c in calls:
            w.writerow([c["job"], c["session"], c["task"], c["addr"], c["turn"], c["name"], c["type"], c["where"], len(c["full"]), len(c["lines"]), c["tok_full"], len(c["shown"]),
                        c["tok_shown"], c["tok_stub"], c["command"][:120].replace("\n", " ")])

    L = []
    P = L.append
    P("# Tool output in the context: baseline and replay of virtualization\n")
    P(f"Jobs: {', '.join(res['jobs'])} ({len(sessions)} sessions). Produced by scripts/tool_output_replay.py. No model was run.\n")
    P("## Validation of the reconstruction (MEASURED vs RECONSTRUCTED)\n")
    v = validation
    P(f"- Tokenizer: {v['tokenizer']}.")
    P(f"- Turns whose prompt is the results of the previous turn's calls: {v['turns_compared']}; rebuilt prompt equals the ledger's measured `prompt` exactly on {v['exact']}, "
      f"and exactly after subtracting the forced closing of the think block ({v['forced_think_close_tokens']} tokens, a constant) on {v['exact_plus_forced_think_close']} more: "
      f"{100 * (v['exact'] + v['exact_plus_forced_think_close']) / max(1, v['turns_compared']):.1f} % of the turns. Other turns: {v['turns_compared'] - v['exact'] - v['exact_plus_forced_think_close']}; "
      f"mean absolute error over all turns {v['mean_abs_error']} tokens, max {v['max_abs_error']}. Sums: {v['rebuilt_prompt_sum']:,} rebuilt + {v['forced_tokens_sum']:,} forced closings vs {v['measured_prompt_sum']:,} measured.")
    P(f"- Turns after which the context was rebuilt (results entered as digest lines, not as new prefill): {v['compaction_turns_detected']} detected; counter `compactions`: {v['compactions_counter']}.")
    P(f"- Results evaluated as new prefill, reconstructed: {v['reconstructed_results_new_prefill']:,} tokens; measured counters pf_tool + pf_mem (character-share attribution): {v['measured_pf_tool_plus_pf_mem']:,}.\n")
    b = baseline
    P("## Baseline per call (RECONSTRUCTED, tokens of the `<tool_response>` block as evaluated)\n")
    P(f"Calls: {b['calls_total']} in the archive; {b['calls_new_prefill']} evaluated as new prefill, {b['calls_in_compaction_digest']} entered through a compaction digest, "
      f"{b['calls_never_evaluated']} never evaluated, {b['calls_unmatched']} unmatched. Cut by the runtime today (> {TOOL_OUTPUT_CHARS} bytes): {b['cut_by_runtime_today']}; "
      f"harness cap (200,000 bytes) hit: {b['harness_cap_200000_hit']}. mem_read calls: {b['mem_read_calls']}, of a cut output: {b['mem_read_of_cut_output']}. "
      f"Bytes per token of shown results: {b['bytes_per_token_shown']}.\n")
    P("| set | calls | p50 | p90 | p99 | max | mean | sum |\n|---|---:|---:|---:|---:|---:|---:|---:|")
    for name, d in [("all results, as shown", b["per_call_tokens_all"]), ("without memory tools, as shown", b["per_call_tokens_tools"]), ("the complete output (not shown in full)", b["per_call_tokens_full_output"])]:
        P(f"| {name} | {d['n']} | {d['p50']} | {d['p90']} | {d['p99']} | {d['max']} | {d['mean']} | {d['sum']:,} |")
    P("\n| shown tokens per call | calls | share of calls | tokens | share of result prefill |\n|---|---:|---:|---:|---:|")
    for r in b["by_size_class"]:
        P(f"| {r['tokens']} | {r['calls']} | {100 * r['call_share']:.1f} % | {r['tokens_sum']:,} | {100 * r['token_share']:.1f} % |")
    P("\n| command type | calls | tokens | share | p50 | p90 | max |\n|---|---:|---:|---:|---:|---:|---:|")
    for r in b["by_command_type"]:
        P(f"| {r['type']} | {r['calls']} | {r['tokens_sum']:,} | {100 * r['token_share']:.1f} % | {r['p50']} | {r['p90']} | {r['max']} |")
    P("\n## Replay (ARITHMETIC)\n")
    P(f"Stub: status line, one header line, first {HEAD_LINES} lines (<= {HEAD_BYTES} bytes), up to {ERR_LINES} error/warning lines, last {TAIL_LINES} lines (<= {TAIL_BYTES} bytes), "
      f"lines cut at {LINE_BYTES} bytes. A result is replaced when its complete output has more tokens than the threshold and the stub is smaller than what is shown today. "
      f"Memory tools and file writes are never replaced. A follow-up read: {a.read_tokens} + 20 prompt tokens and {a.read_generated} generated tokens "
      f"({PREFILL_MS} ms per prompt token, {ms_gen:.1f} ms per generated token derived from gpu_busy_s).\n")
    for scope in ("all tools", "without file reads"):
        rows = [r for r in replay if r["scope"] == scope]
        P(f"### Scope: {scope}\n")
        P("| threshold | replaced calls | stub p50 | new prefill saved | of result prefill | of all evaluated prefill | hidden text used later (any / within 2 turns) | fewer-rebuild effect on repeated prefill |\n|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in rows:
            P(f"| {r['threshold']:,} | {r['virtualized_calls']} ({100 * r['share_of_calls']:.1f} %) | {r['stub_tokens']['p50']} | {r['new_prefill_saved']:,} | {100 * r['saved_share_of_result_prefill']:.1f} % | "
              f"{100 * r['saved_share_of_all_evaluated_prefill']:.1f} % | {r['hidden_use']['any_later_command']} / {r['hidden_use']['within_2_turns']} | {r['repeated_prefill_saved_by_fewer_rebuilds']:,} |")
        P("\n| threshold | follow-up reads | reads | net new prefill saved | of result prefill | generated tokens added | GPU s saved | of GPU busy time |\n|---:|---|---:|---:|---:|---:|---:|---:|")
        for r in rows:
            for n in r["net"]:
                P(f"| {r['threshold']:,} | {n['follow_up']} | {n['reads']} | {n['net_new_prefill_saved']:,} | {100 * n['net_share_of_result_prefill']:.1f} % | {n['generated_added']:,} | {n['gpu_s_saved']} | {100 * n['gpu_share']:.2f} % |")
        P("\nResults over the threshold that reached the context only as a digest line of a rebuild (cut to 1,500 bytes there today):\n")
        P("| threshold | results | digest tokens today | with the stub |\n|---:|---:|---:|---:|")
        for r in rows:
            d = r["digest"]
            P(f"| {r['threshold']:,} | {d['results_over_threshold_that_entered_by_digest']} | {d['digest_tokens_today']:,} | {d['digest_tokens_with_stub']:,} |")
        P("\nBy command type (replaced calls, tokens saved, calls whose hidden text a later command used):\n")
        for r in rows:
            P(f"- {r['threshold']:,}: " + ("; ".join(f"{k} {v['calls']} calls, {v['saved']:,} saved, {v['hidden_text_used']} used" for k, v in r["saved_by_type"].items()) or "none"))
        P("")
    P("Control, the existing cut made harder (option `tool_output_chars`, today 6,000; no stub, no new tool; ARITHMETIC):\n")
    P("| tool_output_chars | results cut | new prefill saved | of result prefill | of all evaluated prefill |\n|---:|---:|---:|---:|---:|")
    for h in harder:
        P(f"| {h['tool_output_chars']:,} | {h['calls_cut']} | {h['new_prefill_saved']:,} | {100 * h['saved_share_of_result_prefill']:.1f} % | {100 * h['saved_share_of_all_evaluated_prefill']:.1f} % |")
    P("")
    P("Examples of hidden text used by a later command (lowest threshold replayed, all tools):\n")
    for e in min((r for r in replay if r["scope"] == "all tools"), key=lambda r: r["threshold"])["hidden_use"]["examples"]:
        P(f"- {e['task']}: `{e['cmd']}` -> `{e['string']}` used {e['turns_later']} turn(s) later")
    P(f"\nTurns that only looked something up in memory today (mem_read / mem_search): {b['memory_lookup_turns']}, median generated tokens {b['memory_lookup_turn_generated_p50']} "
      f"(all turns: {b['turn_generated_p50']}).")
    P(f"\nMeasured totals of these sessions: evaluated prompt tokens {measured['prefill_evaluated']:,}, generated {measured['generated']:,}, pf_tool {measured['pf_tool']:,}, pf_mem {measured['pf_mem']:,}, "
      f"compact_evaluated {measured['compact_evaluated']:,} in {measured['compactions']} rebuilds ({measured['stalls']} by stall), GPU busy {measured['gpu_busy_s']:.0f} s.")
    open(os.path.join(out_dir, "tool_output_replay.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    sys.exit(main())
