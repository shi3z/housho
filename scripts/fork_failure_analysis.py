#!/usr/bin/env python3
"""What the branches of thought forks did, from the agents' own command histories and the server-side ledger.

usage: fork_failure_analysis.py <job dir> <out prefix>   -> <prefix>_branches.csv, <prefix>_forks.csv, <prefix>.md
A branch's commands are those the runtime ran in the branch's copy of the workspace (cd '<branch dir>' && ...),
assigned to the ledger's branch record by position in its fork and by time. No verifier output is read.

Per branch: commands, commands that write under the branch's workspace, commands that look like a check (a test
runner, a build, a compare, running the produced program), failed commands, waiting (sleep) time, commands the
harness no longer answered, tokens, how it ended.
Overlap: the share of a branch's commands (text, without the cd prefix) that another branch of the same fork also
ran (the highest such share over the other branches), and the share that the lead had already run before the fork.
"""
import csv, glob, json, os, re, sys
job, prefix = sys.argv[1].rstrip("/"), sys.argv[2]
CD = re.compile(r"^cd '(/tmp/housho-branches/[^']+?)/?' && ")
CHECK = re.compile(r"\b(pytest|make\b|ctest|cargo test|go test|npm test|diff\b|cmp\b|md5sum|sha256sum|gcc|g\+\+|cc\b|python3? [^\n|;]*\.py|\./[A-Za-z0-9_./-]+|vim -|qemu-system|systemctl status|curl|nc\b|telnet|Rscript|ocamlrun|runtest)")
BR = re.compile(r"/tmp/housho-branches/[^/' ]+/(\d+)(?=[/' ]|$)")
BRP = re.compile(r"/tmp/housho-branches/[^/' ]+/\d+/?")          # the branch's own directory, removed before commands are compared
FILES = re.compile(r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)+|[A-Za-z0-9_-]+\.[A-Za-z]{1,5}\b")
def norm(c): return re.sub(r"\s+", " ", c).strip()
def writes(cmd, d):
    if re.search(r"(^|&& |; ): > |cat > |python3? - <<|<<'?[A-Z_]+'? > ", cmd) or re.search(r":\s*>\s*'", cmd): return True                                   # the runtime's write_file / edit_file
    if re.search(r"(^|[^2&])>>?\s*['\"]?(?!/tmp/|/dev/)[A-Za-z0-9_./-]", cmd): return True   # redirect to a path not under /tmp
    return bool(re.search(r"\b(sed\s+-i|patch\b|git\s+apply|cp\b|mv\b|tee\b)", cmd))
B, F = [], []
for lp in sorted(glob.glob(os.path.join(job, "serve", "ledger", "s*.json"))):
    L = json.load(open(lp)); sid = L["session_id"]
    try: S = json.load(open(os.path.join(job, "serve", sid, "session.json")))
    except Exception: continue
    tr = [dict(x, t=float(x["t"]), dur_s=float(x["dur_s"])) for x in S.get("trace", [])]
    br = sorted([b for b in L["branches"] if b["role"] == "branch"], key=lambda b: int(b["branch_id"][1:]))
    if not br: continue
    lead = [b for b in L["branches"] if b["role"] == "lead"][0]
    # forks: a branch that starts after every earlier branch has ended opens a new fork
    forks, end = [], -1
    for b in br:
        if b["t_start_s"] > end + 1.0 or not forks: forks.append([])
        forks[-1].append(b); end = max(end, b.get("t_end_s") or b["t_start_s"])
    for fi, fb in enumerate(forks):
        t0 = min(b["t_start_s"] for b in fb); t1 = max(b.get("t_end_s") or 0 for b in fb)
        lead_before = {norm(x["command"]) for x in tr if x["t"] < t0 and not BR.search(x["command"])}
        lead_failed = {norm(x["command"]) for x in tr if x["t"] < t0 and not BR.search(x["command"]) and str(x["exit_code"]) != "0"}
        n0 = sum(1 for b in fb if b["t_start_s"] < t0 + 5)           # branches started together; later ones are restarts
        rows = []
        for k, b in enumerate(fb):
            cmds = []
            for x in tr:
                m = BR.search(x["command"])
                if x["command"].startswith("rm -rf '/tmp/housho-branches"): continue      # the runtime's copy of the workspace, not the branch's command
                if m and m.group(1) == str(k) and b["t_start_s"] - 2 <= x["t"] <= (b.get("t_end_s") or 1e18) + 2:
                    cmds.append(dict(x, body=norm(BRP.sub("", CD.sub("", x["command"])))))
            c = b.get("counters") or {}
            body = [x["body"] for x in cmds if not x["body"].startswith("find . \\(")]
            w = [x for x in cmds if writes(x["body"], "")]; ch = [x for x in cmds if CHECK.search(x["body"]) and not writes(x["body"], "")]
            sleep = sum(x["dur_s"] for x in cmds if re.match(r"sleep \d+", x["body"]))
            last_w = max((x["t"] for x in w), default=None)
            after_w = [x for x in cmds if last_w is not None and x["t"] > last_w]
            rows.append({"task": L["task_id"], "fork": fi + 1, "branch": b["branch_id"], "position": k, "restart": int(k >= n0),
                         "t_start_s": round(b["t_start_s"]), "t_end_s": round(b.get("t_end_s") or 0), "lived_s": round((b.get("t_end_s") or 0) - b["t_start_s"]),
                         "status": c.get("status"), "ended_with_session": int(abs((b.get("t_end_s") or 0) - (lead.get("t_end_s") or 0)) < 1.5),
                         "turns": c.get("turns"), "generated": b["scheduler"]["conversation"]["generated_tokens"], "thinking": c.get("thinking_tokens"),
                         "prefill_evaluated": b["scheduler"]["conversation"]["prefill_tokens"], "inherited": b["scheduler"]["conversation"]["fork_inherited_tokens"],
                         "commands": len(cmds), "write_commands": len(w), "check_commands": len(ch), "checks_exit_0": sum(1 for x in ch if str(x["exit_code"]) == "0"),
                         "failed_commands": sum(1 for x in cmds if str(x["exit_code"]) != "0"), "unanswered_commands": sum(1 for x in cmds if x["output_head"].startswith("no answer from the harness")),
                         "exec_s": round(sum(x["dur_s"] for x in cmds)), "sleep_s": round(sleep), "commands_after_last_write": len(after_w) if last_w is not None else "",
                         "commands_naming_shared_workspace": sum(1 for x in cmds if re.search(r"(^|[\s'\"=])/app(/|\b)", x["body"])),
                         "repeats_lead_command_share": round(sum(1 for x in body if x in lead_before) / len(body), 2) if body else "",
                         "repeats_lead_failed_commands": sum(1 for x in body if x in lead_failed), "_set": set(body), "_files": {f for x in body for f in FILES.findall(x) if not f.startswith(("tmp/", "dev/"))},
                         "files_named": len({f for x in body for f in FILES.findall(x)}), "first_commands": " ;; ".join(body[:3])[:300]})
        for r in rows:
            o = [len(r["_set"] & q["_set"]) / len(r["_set"]) for q in rows if q is not r and r["_set"]]
            r["max_overlap_with_other_branch"] = round(max(o), 2) if o else ""
            o = [len(r["_files"] & q["_files"]) / len(r["_files"] | q["_files"]) for q in rows if q is not r and (r["_files"] | q["_files"])]
            r["max_file_overlap_with_other_branch"] = round(max(o), 2) if o else ""
        gen = sum(r["generated"] for r in rows)
        F.append({"task": L["task_id"], "fork": fi + 1, "t_start_s": round(t0), "t_end_s": round(t1), "open_when_session_ended": int(any(r["ended_with_session"] for r in rows)),
                  "initial_branches": n0, "restarts": len(rows) - n0, "generated": gen, "session_generated": L["generated"]["total"], "share_of_session": round(gen / L["generated"]["total"], 2),
                  "branches_with_writes": sum(1 for r in rows if r["write_commands"]), "branches_with_check_exit_0": sum(1 for r in rows if r["checks_exit_0"]),
                  "branches_ended_done": sum(1 for r in rows if str(r["status"]).startswith("done")), "state_adopted": S.get("result", {}).get("branch_state_adopted", ""),
                  "median_turns": sorted(r["turns"] or 0 for r in rows)[len(rows) // 2], "median_lived_s": sorted(r["lived_s"] for r in rows)[len(rows) // 2],
                  "mean_max_overlap": round(sum(r["max_overlap_with_other_branch"] or 0 for r in rows) / len(rows), 2),
                  "mean_max_file_overlap": round(sum(r["max_file_overlap_with_other_branch"] or 0 for r in rows) / len(rows), 2)})
        for r in rows: r.pop("_set"); r.pop("_files"); B.append(r)
for path, rows in ((prefix + "_branches.csv", B), (prefix + "_forks.csv", F)):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
M = ["| Task | Fork | Start (s) | End (s) | Open at session end | Initial branches | Restarts | Generated | Share of session | Branches that wrote | with a check that exited 0 | ended done | Median turns | Median life (s) | Mean highest command overlap | Mean highest overlap of files named |", "|" + "---|" * 16]
for f in F: M.append("| " + " | ".join(str(f[k]) for k in ("task", "fork", "t_start_s", "t_end_s", "open_when_session_ended", "initial_branches", "restarts", "generated", "share_of_session", "branches_with_writes", "branches_with_check_exit_0", "branches_ended_done", "median_turns", "median_lived_s", "mean_max_overlap", "mean_max_file_overlap")) + " |")
n = len(B); st = {}
for r in B: st[str(r["status"])] = st.get(str(r["status"]), 0) + 1
tv = sorted(r["turns"] or 0 for r in B)
M += ["", f"Branches: {n}. Status: {st}. Turns: median {tv[n // 2]}, 25 % {tv[n // 4]}, 75 % {tv[3 * n // 4]}, max {tv[-1]}.",
      f"Wrote in their workspace: {sum(1 for r in B if r['write_commands'])}. Ran a check: {sum(1 for r in B if r['check_commands'])}; a check that exited 0: {sum(1 for r in B if r['checks_exit_0'])}.",
      f"Repeated at least one command the lead had failed with: {sum(1 for r in B if r['repeats_lead_failed_commands'])}. Mean share of commands already run by the lead: {sum(r['repeats_lead_command_share'] or 0 for r in B) / n:.2f}.",
      f"Highest overlap with another branch of the same fork: mean {sum(r['max_overlap_with_other_branch'] or 0 for r in B) / n:.2f}; branches at 0.5 or more: {sum(1 for r in B if (r['max_overlap_with_other_branch'] or 0) >= 0.5)}.",
      f"Files named (Jaccard, highest with another branch of the same fork): mean {sum(r['max_file_overlap_with_other_branch'] or 0 for r in B) / n:.2f}; branches at 0.5 or more: {sum(1 for r in B if (r['max_file_overlap_with_other_branch'] or 0) >= 0.5)}.",
      f"Branches with a command that names the lead's workspace (/app) instead of their copy: {sum(1 for r in B if r['commands_naming_shared_workspace'])}; such commands: {sum(r['commands_naming_shared_workspace'] for r in B)} of {sum(r['commands'] for r in B)}.",
      f"Waiting in sleep: {sum(r['sleep_s'] for r in B):,} s of {sum(r['exec_s'] for r in B):,} s of command time. Commands the harness no longer answered: {sum(r['unanswered_commands'] for r in B)}.",
      f"Generated in branches: {sum(r['generated'] for r in B):,}; in restarts: {sum(r['generated'] for r in B if r['restart']):,}."]
open(prefix + ".md", "w").write("\n".join(M) + "\n"); print("\n".join(M))
