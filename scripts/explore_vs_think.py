#!/usr/bin/env python3
"""From thinking to acting, per task and run: what was run before the first file change, how often the agent
looked at the environment and checked, and how many tokens it generated per command (read-only; serve/s*/session.json).

usage: explore_vs_think.py <results dir> <run> [<run> ...] [--out file.md]
Command classes (first match): write (creates or changes a file), check (runs a test or a program), setup
(installs or starts something), inspect (reads files or lists things), other. The patterns for write and check are
those of failure_analysis.py. The runtime's own file plumbing is left out.
"""
import glob, json, os, re, sys, statistics as st

WRITE = re.compile(r"printf %s '[A-Za-z0-9+/=]{8,}'|cat\s*>+\s*\S+\s*<<|\btee\b|\bsed -i\b|\bpatch\b|git apply|>\s*/(app|workspace|root|home)\S+\.\w+")
PROBE = re.compile(r"^(mkdir -p \"\$\(dirname|test -f '|stat -c '%s %Y')")
TEST = re.compile(r"\bpytest\b|\bunittest\b|\bctest\b|make\s+(test|check)|cargo test|go test|npm (run )?test|bun test|lake build|\blean\b|\./[\w./-]*test[\w.-]*|python3? \S*test\S*\.py|g\+\+ .*&&\s*\./|gcc .*&&\s*\./|\./a\.out|python3? (-c|-|\S+\.py)")
SETUP = re.compile(r"\b(apt(-get)?|pip3?|conda|npm|opam|cargo|gem) (install|add|update)\b|\bsystemctl\b|\bservice \w+ (re)?start\b|\bnohup\b|&\s*$")
INSPECT = re.compile(r"^\s*(cd \S+\s*(&&|;)\s*)?(ls|cat|head|tail|find|grep|rg|sed -n|wc|file|stat|which|type|echo|pwd|tree|du|df|ps|env|uname|id|git (status|log|diff|show)|less|awk|xxd|hexdump|strings|nl)\b")
def kind(c):
    if WRITE.search(c): return "write"
    if TEST.search(c): return "check"
    if SETUP.search(c): return "setup"
    if INSPECT.search(c): return "inspect"
    return "other"

args = [a for a in sys.argv[1:] if not a.startswith("--")]
root, runs = args[0], args[1:]
outp = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
if outp: args.remove(outp); runs = args[1:]
data = {}
for run in runs:
    for p in sorted(glob.glob(os.path.join(root, run, "serve", "s*", "session.json"))):
        d = json.load(open(p)); r = d.get("result", {}); task = d.get("options", {}).get("task_id")
        tr = [e for e in d.get("trace", []) if not PROBE.search(e["command"])]
        if not task: continue
        ks = [kind(e["command"]) for e in tr]
        fw = next((i for i, k in enumerate(ks) if k == "write"), None)
        before = ks[:fw] if fw is not None else ks
        gaps = [b["t"] - a["t"] - a.get("dur_s", 0) for a, b in zip(tr, tr[1:])]
        gen = float(r.get("generated_tokens") or 0); wall = float(r.get("wall_s") or 0)
        data[(run, task)] = dict(n=len(tr), first_cmd=tr[0]["t"] if tr else None, first_write=tr[fw]["t"] if fw is not None else None,
            before=len(before), b_inspect=before.count("inspect"), b_check=before.count("check"), b_setup=before.count("setup"), b_other=before.count("other"),
            inspect=ks.count("inspect"), check=ks.count("check"), write=ks.count("write"), tok_per_cmd=gen / len(tr) if tr else None,
            gap=st.median(gaps) if gaps else None, per_min=len(tr) / (wall / 60) if wall else None,
            out_kb=sum(e.get("output_bytes", 0) for e in tr) / 1024, think=float(r.get("think_tokens") or 0), gen=gen, turns=r.get("turns"))
rew = {}
import csv
for run in runs:
    p = os.path.join(root, run, "trials.csv")
    if os.path.exists(p):
        for r in csv.DictReader(open(p)): rew[(run, r["task"])] = r["reward"]
short = lambda j: j.replace("pilot_think_", "").replace("pilot_", "")
f = lambda v, d=0: "–" if v is None else f"{v:,.{d}f}"
out = [f"# From thinking to acting ({', '.join(short(r) for r in runs)})\n",
       "Solved: 1, 0, or `n/a` where the verifier gave no result (not counted either way). Before the first write: commands run before the "
       "first command that creates or changes a file, by class (inspect / check / setup / other). Tokens per command: generated tokens of the "
       "task divided by its commands. Gap: median time between the end of one command and the start of the next (thinking and generation). "
       "Output: what the commands returned, total.\n"]
tasks = sorted({t for _, t in data})
for t in tasks:
    out.append(f"## {t}\n")
    out.append("| run | solved | commands | first command (s) | first write (s) | before first write: n (inspect/check/setup/other) | inspect | check | write | commands/min | tokens/command | gap (s, median) | output (KiB) | thinking share |")
    out.append("|" + "---|" * 14)
    for run in runs:
        x = data.get((run, t))
        if not x: continue
        s = rew.get((run, t), ""); s = "n/a" if s == "" else str(int(float(s)))
        out.append(f"| {short(run)} | {s} | {x['n']} | {f(x['first_cmd'])} | {f(x['first_write'])} | {x['before']} ({x['b_inspect']}/{x['b_check']}/{x['b_setup']}/{x['b_other']}) | {x['inspect']} | {x['check']} | {x['write']} | "
                   f"{f(x['per_min'], 2)} | {f(x['tok_per_cmd'])} | {f(x['gap'], 1)} | {f(x['out_kb'])} | {f(x['think'] / x['gen'], 2) if x['gen'] else '–'} |")
    out.append("")
out.append("## Per run, over the tasks\n")
out.append("| run | commands | commands/min (median) | tokens/command (median) | gap (s, median of medians) | inspect | check | write | output (KiB) | first command (s, median) | first write (s, median) |")
out.append("|" + "---|" * 11)
for run in runs:
    xs = [v for (r, _), v in data.items() if r == run]
    m = lambda k: (lambda v: st.median(v) if v else None)([x[k] for x in xs if x[k] is not None])
    out.append(f"| {short(run)} | {sum(x['n'] for x in xs)} | {f(m('per_min'), 2)} | {f(m('tok_per_cmd'))} | {f(m('gap'), 1)} | {sum(x['inspect'] for x in xs)} | {sum(x['check'] for x in xs)} | "
               f"{sum(x['write'] for x in xs)} | {f(sum(x['out_kb'] for x in xs))} | {f(m('first_cmd'))} | {f(m('first_write'))} |")
text = "\n".join(out)
if outp: open(outp, "w").write(text + "\n")
print(text)
