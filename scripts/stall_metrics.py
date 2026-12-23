#!/usr/bin/env python3
"""Stalls, what answered them and what followed, per job and per session (docs/stall-append-protocol.md).

usage: stall_metrics.py <job dir> [more job dirs] [--out DIR]

Reads (never writes into the job directory):
  serve/s*/session.json            result counters, "trace" (commands: t, dur_s, command) and, from the binary of
                                   branch vcm3-speed with events, "events" (stall, progress, compaction, end)
  serve/ledger/s*.events.jsonl     the same events, written as they happen (used when session.json has none)
  harbor/<trial>/result.json       reward of the trial (trials.csv when that file is missing)
  stats_before.json, stats_after.json   prefill_tokens of the server over the job
Writes <out>/<job>.stall_metrics.json and .md (default out: <parent of the job dir>/_analysis) and prints the markdown.

A field that the job does not record is reported as missing (JSON null, "missing" in the table), never as 0.

Definitions
  stalls               result.stalls: the agent went stall_turns turns without a file change or a new test outcome
  appended notices     result.stall_appends: stalls answered by a notice appended to the context (stall_append)
  rebuilds             result.compactions; by reason: stall = result.compactions_stall, budget = the rest
  repeated actions     commands of the session trace (entries with a "command", sandbox operations left out) identical
                       to one of the session's previous 12 commands; consecutive = identical to the one before
  recovery             events: turns from a stall to the same agent's next progress event of kind file_change or
                       test_outcome (median, max over the stalls that recovered; the others are counted as not recovered)
  stall after stall    events: share of stalls whose next stall or progress event (same agent) is a stall
  largest context      events: context_len_max of the "end" events (context length at turn boundaries, evaluated tokens);
                       without an "end" event the largest length in the other events, marked "lower bound"
  evaluated again      result.compact_evaluated + pf_strip + pf_fork (the "again: ..." keys of summary.json
                       useful_throughput.prefill_by_kind). Share, job: over stats prefill_tokens (after - before), as in
                       summary.json. Share, session: over the session's prompt tokens by kind (pf_initial + pf_tool +
                       pf_mem + pf_other + the three "again" counters), the server counter being per job only.
"""
import csv, glob, json, os, re, statistics, sys

PROGRESS = ("file_change", "test_outcome")
WINDOW = 12


def load(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def num(d, k):
    v = (d or {}).get(k)
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def add(*v):
    return None if any(x is None for x in v) else sum(v)


def ratio(a, b, nd=3):
    return None if a is None or not b else round(a / b, nd)


def read_events(job, sid, S):
    ev = (S or {}).get("events")
    if isinstance(ev, list):
        return ev, "session.json"
    p = os.path.join(job, "serve", "ledger", sid + ".events.jsonl")
    if os.path.exists(p):
        out = []
        with open(p) as f:
            for line in f:
                try:
                    out.append(json.loads(line))
                except ValueError:
                    pass
        return out, "ledger"
    return None, None


def repeated(trace):
    if not isinstance(trace, list):
        return None, None, None
    cmds = [c.get("command") for c in trace if isinstance(c, dict) and isinstance(c.get("command"), str) and c.get("op") in (None, "", "exec")]
    rep = sum(1 for i, c in enumerate(cmds) if c in cmds[max(0, i - WINDOW):i])
    cons = sum(1 for i, c in enumerate(cmds) if i and c == cmds[i - 1])
    return len(cmds), rep, cons


def event_metrics(events):
    """Per-stall records and the figures over them. None when the job has no events."""
    if events is None:
        return None
    by_agent = {}
    for e in events:
        if isinstance(e, dict):
            by_agent.setdefault(e.get("agent"), []).append(e)
    stalls, other_progress, lens, ends, compactions = [], 0, [], [], []
    for agent, evs in by_agent.items():
        for i, e in enumerate(evs):
            k = e.get("event")
            for key in ("context_len", "context_len_before", "context_len_after"):
                if isinstance(e.get(key), (int, float)):
                    lens.append(e[key])
            if k == "end" and isinstance(e.get("context_len_max"), (int, float)):
                ends.append(e["context_len_max"])
            if k == "compaction":
                compactions.append({x: e.get(x) for x in ("agent", "turn", "t", "reason", "evaluated", "reused", "context_len_before", "context_len_after")})
            if k == "progress" and e.get("kind") not in PROGRESS:
                other_progress += 1
            if k != "stall":
                continue
            rec = {"agent": agent, "turn": e.get("turn"), "t": e.get("t"), "answered": e.get("answered"), "context_len": e.get("context_len"),
                   "recovery_turns": None, "next_is_stall": False}
            for n in evs[i + 1:]:
                if n.get("event") == "stall":
                    rec["next_is_stall"] = True
                    break
                if n.get("event") == "progress" and n.get("kind") in PROGRESS:
                    break
            for n in evs[i + 1:]:
                if n.get("event") == "progress" and n.get("kind") in PROGRESS:
                    if isinstance(n.get("turn"), int) and isinstance(e.get("turn"), int):
                        rec["recovery_turns"] = n["turn"] - e["turn"]
                    break
            stalls.append(rec)
    rec_t = [s["recovery_turns"] for s in stalls if s["recovery_turns"] is not None]
    return {"stall_events": len(stalls),
            "answered_append": sum(1 for s in stalls if s["answered"] == "append"),
            "answered_rebuild": sum(1 for s in stalls if s["answered"] == "rebuild"),
            "recovered": len(rec_t), "not_recovered": len(stalls) - len(rec_t),
            "recovery_turns_median": statistics.median(rec_t) if rec_t else None,
            "recovery_turns_max": max(rec_t) if rec_t else None,
            "stall_after_stall": sum(1 for s in stalls if s["next_is_stall"]),
            "stall_after_stall_share": ratio(sum(1 for s in stalls if s["next_is_stall"]), len(stalls)),
            "largest_context_len": max(ends) if ends else (max(lens) if lens else None),
            "largest_context_len_kind": "measured" if ends else ("lower bound" if lens else None),
            "compaction_events": {"budget": sum(1 for c in compactions if c["reason"] == "budget"), "stall": sum(1 for c in compactions if c["reason"] == "stall")},
            "progress_events_other_kinds": other_progress,
            "stalls": stalls, "compactions": compactions}


def rewards(job):
    out = {}
    for d in glob.glob(os.path.join(job, "harbor", "*__*")):
        r = load(os.path.join(d, "result.json"))
        if r is not None:
            out[os.path.basename(d)] = ((r.get("verifier_result") or {}).get("rewards") or {}).get("reward")
    try:
        with open(os.path.join(job, "trials.csv")) as f:
            for row in csv.DictReader(f):
                if row.get("trial") and out.get(row["trial"]) is None and row.get("reward") not in (None, ""):
                    out[row["trial"]] = float(row["reward"])
    except (OSError, ValueError):
        pass
    return out


def analyse(job):
    job = job.rstrip("/")
    rw = rewards(job)
    sessions = []
    files = sorted(glob.glob(os.path.join(job, "serve", "s*", "session.json")), key=lambda p: int(re.sub(r"\D", "", os.path.basename(os.path.dirname(p))) or 0))
    for p in files:
        sid = os.path.basename(os.path.dirname(p))
        S = load(p)
        if S is None:
            sessions.append({"session": sid, "unreadable": True})
            continue
        R, O = S.get("result") or {}, S.get("options") or {}
        trial = O.get("trial_id")
        reward = rw.get(trial)
        events, src = read_events(job, sid, S)
        em = event_metrics(events)
        n_cmd, rep, cons = repeated(S.get("trace"))
        again = add(num(R, "compact_evaluated"), num(R, "pf_strip"), num(R, "pf_fork"))
        by_kind = add(again, num(R, "pf_initial"), num(R, "pf_tool"), num(R, "pf_mem"), num(R, "pf_other"))
        comp, comp_stall = num(R, "compactions"), num(R, "compactions_stall")
        row = {"session": sid, "task": O.get("task_id"), "trial": trial, "stall_append_option": O.get("stall_append"),
               "status": R.get("status"), "turns": num(R, "turns"),
               "solved": None if reward is None else bool(reward >= 1), "reward": reward,
               "stalls": num(R, "stalls"), "stall_appends": num(R, "stall_appends"),
               "rebuilds": comp, "rebuilds_stall": comp_stall, "rebuilds_budget": None if comp is None or comp_stall is None else comp - comp_stall,
               "commands": n_cmd, "repeated_actions": rep, "repeated_consecutive": cons,
               "evaluated_again_tokens": again, "evaluated_again_stall_tokens": num(R, "compact_evaluated_stall"),
               "prompt_tokens_by_kind": by_kind, "evaluated_again_share": ratio(again, by_kind),
               "events_source": src}
        for k in ("stall_events", "answered_append", "answered_rebuild", "recovered", "not_recovered", "recovery_turns_median", "recovery_turns_max",
                  "stall_after_stall", "stall_after_stall_share", "largest_context_len", "largest_context_len_kind", "compaction_events",
                  "progress_events_other_kinds", "stalls", "compactions"):
            row[k if k not in ("stalls", "compactions") else k + "_list"] = None if em is None else em[k]
        sessions.append(row)

    ok = [s for s in sessions if not s.get("unreadable")]

    def tot(k):
        v = [s.get(k) for s in ok]
        return None if not v or any(x is None for x in v) else sum(v)

    all_stalls = [x for s in ok for x in (s.get("stalls_list") or [])]
    have_events = bool(ok) and all(s.get("events_source") for s in ok)
    rec_t = [x["recovery_turns"] for x in all_stalls if x["recovery_turns"] is not None]
    b, a = load(os.path.join(job, "stats_before.json")), load(os.path.join(job, "stats_after.json"))
    pre = None if a is None or num(a, "prefill_tokens") is None else num(a, "prefill_tokens") - (num(b, "prefill_tokens") or 0)
    ctx = [s["largest_context_len"] for s in ok if s.get("largest_context_len") is not None]
    solved = [s["solved"] for s in ok]
    J = {"job": os.path.basename(job), "path": job, "sessions": len(sessions), "sessions_unreadable": len(sessions) - len(ok),
         "events_recorded": have_events,
         "solved": sum(1 for x in solved if x), "solved_unknown": sum(1 for x in solved if x is None),
         "stalls": tot("stalls"), "stall_appends": tot("stall_appends"),
         "rebuilds": tot("rebuilds"), "rebuilds_stall": tot("rebuilds_stall"), "rebuilds_budget": tot("rebuilds_budget"),
         "stalls_per_session": ratio(tot("stalls"), len(ok)),
         "commands": tot("commands"), "repeated_actions": tot("repeated_actions"), "repeated_consecutive": tot("repeated_consecutive"),
         "repeated_actions_share": ratio(tot("repeated_actions"), tot("commands")),
         "stall_events": tot("stall_events") if have_events else None,
         "recovered": len(rec_t) if have_events else None, "not_recovered": len(all_stalls) - len(rec_t) if have_events else None,
         "recovery_turns_median": statistics.median(rec_t) if have_events and rec_t else None,
         "recovery_turns_max": max(rec_t) if have_events and rec_t else None,
         "stall_after_stall": sum(1 for x in all_stalls if x["next_is_stall"]) if have_events else None,
         "stall_after_stall_share": ratio(sum(1 for x in all_stalls if x["next_is_stall"]), len(all_stalls)) if have_events else None,
         "largest_context_len": max(ctx) if have_events and ctx else None,
         "evaluated_again_tokens": tot("evaluated_again_tokens"), "evaluated_again_stall_tokens": tot("evaluated_again_stall_tokens"),
         "prefill_tokens": pre, "evaluated_again_share": ratio(tot("evaluated_again_tokens"), pre),
         "window": WINDOW, "progress_kinds": list(PROGRESS), "per_session": sessions}
    return J


def cell(v, pct=False):
    if v is None:
        return "missing"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if pct:
        return "%.1f %%" % (100 * v)
    if isinstance(v, float):
        return ("%.1f" % v) if v != int(v) else str(int(v))
    return str(v)


COLS = [("Stalls", "stalls"), ("Appended notices", "stall_appends"), ("Rebuilds: stall", "rebuilds_stall"), ("Rebuilds: budget", "rebuilds_budget"),
        ("Rebuilds: all", "rebuilds"), ("Repeated actions (of commands)", None), ("Consecutive repeats", "repeated_consecutive"),
        ("Recovery turns: median", "recovery_turns_median"), ("max", "recovery_turns_max"), ("Stalls not recovered", "not_recovered"),
        ("Stall after stall", "stall_after_stall_share"), ("Largest context", "largest_context_len"),
        ("Evaluated again, tokens", "evaluated_again_tokens"), ("share", "evaluated_again_share"), ("Solved", "solved")]


def table_row(first, r, solved_text=None):
    out = [first]
    for title, k in COLS:
        if k is None:
            out.append("%s (%s)" % (cell(r.get("repeated_actions")), cell(r.get("commands"))))
        elif k == "solved" and solved_text is not None:
            out.append(solved_text)
        elif k == "largest_context_len" and r.get("largest_context_len_kind") == "lower bound":
            out.append(">= " + cell(r.get(k)))
        else:
            out.append(cell(r.get(k), pct=k.endswith("_share")))
    return "| " + " | ".join(out) + " |"


def markdown(J):
    L = ["## %s" % J["job"], "",
         "Sessions: %d%s. Stall, progress and compaction events: %s." %
         (J["sessions"], (", %d unreadable" % J["sessions_unreadable"]) if J["sessions_unreadable"] else "",
          "recorded" if J["events_recorded"] else "not recorded by this binary (recovery, stall after stall and largest context are missing)"),
         "Stalls per session: %s. Prompt tokens evaluated over the job (server counter): %s." % (cell(J["stalls_per_session"]), cell(J["prefill_tokens"])), "",
         "| Session / task | " + " | ".join(t for t, _ in COLS) + " |", "|---|" + "---:|" * len(COLS)]
    unknown = (", %d unknown" % J["solved_unknown"]) if J["solved_unknown"] else ""
    L.append(table_row("**job**", J, "%d of %d%s" % (J["solved"], J["sessions"], unknown)))
    for s in J["per_session"]:
        if s.get("unreadable"):
            L.append("| %s | session.json unreadable |" % s["session"] + " |" * (len(COLS) - 1))
        else:
            L.append(table_row("%s %s" % (s["session"], s.get("task") or "task missing"), s))
    L += ["", "Repeated action: a command identical to one of the session's previous %d commands. Recovery: turns from a stall to the next "
          "file change or new test outcome. Share of evaluated-again tokens: job row over the server's prefill_tokens, session rows over the "
          "session's prompt tokens by kind." % J["window"], ""]
    return "\n".join(L)


def main():
    args = sys.argv[1:]
    out = None
    if "--out" in args:
        i = args.index("--out")
        out = args[i + 1]
        del args[i:i + 2]
    if not args:
        sys.exit(__doc__)
    for job in args:
        if not os.path.isdir(os.path.join(job, "serve")):
            print("## %s\n\nno serve/ directory: not a job directory\n" % job)
            continue
        J = analyse(job)
        md = markdown(J)
        o = out or os.path.join(os.path.dirname(os.path.abspath(J["path"])), "_analysis")
        try:
            os.makedirs(o, exist_ok=True)
            with open(os.path.join(o, J["job"] + ".stall_metrics.json"), "w") as f:
                json.dump(J, f, indent=1)
            with open(os.path.join(o, J["job"] + ".stall_metrics.md"), "w") as f:
                f.write(md)
        except OSError as e:
            print("could not write to %s: %s" % (o, e), file=sys.stderr)
        print(md)


if __name__ == "__main__":
    main()
