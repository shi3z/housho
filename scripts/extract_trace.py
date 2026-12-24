#!/usr/bin/env python3
"""Extract the SHAPE of the agent sessions of a load job for tests/trace_replay.cpp.

usage: extract_trace.py <job dir> [-o trace.json] [--system-prefix 2152]

Reads (never writes into the job directory):
  serve/ledger/s*.json            session start (started_unix_ms)
  serve/ledger/s*.turns.jsonl     one line per finished turn: t_s (turn END, session clock), generated, prompt, prompt_cached
  serve/ledger/s*.events.jsonl    (newer servers only) compaction events: evaluated, reused, turn
  serve/s*/session.json           result counters (compactions, compact_evaluated, compact_reused) and the tool trace:
                                  only "t" and "dur_s" of each call are read
  stats_before.json / stats_after.json   totals of the job, copied as reference figures

Writes token counts and timings ONLY: no task id, no trial id, no command, no tool output, no text of any kind.
Session ids are renumbered a1, a2, ... in order of start.

Output (format "housho-trace-1"):
  system_prefix   tokens of the system prompt every session starts with (shared between sessions, parked as a snapshot)
  sessions[]:
    start_s       offset of the session start from the first session start
    turns[]:
      prompt      prompt tokens of the turn as logged (turn 1 includes the system prefix)
      gen         tokens generated
      tool_s      tool time after this turn, before the next one is submitted (sum of the logged call durations)
      end_s       logged end of the turn on the session clock (reference only; the replay does not use it)
      compact     only when a compaction rebuilt the context BEFORE this turn: {"evaluated": E, "reused": R}
                  (the agent released its context, created a new one and evaluated R + E tokens, of which the first R
                  came from the parked system-prompt snapshot)
    compactions   "events" (exact, from the event log) or "reconstructed"

Reconstruction of compactions when the job has no event log (jobs recorded before events existed). Known per session:
the number of compactions N and the sums of evaluated and reused tokens. Not logged: before which turn each one ran.
  1. A turn after the first whose prompt is at most 6 tokens follows a budget compaction (the agent clears what was
     pending, so only the assistant marker is left to evaluate): such turns are taken first.
  2. The rest are placed one at a time before the turn at which the simulated context (reused + evaluated after a
     compaction, plus prompt and generated tokens of every turn since) is longest.
  Every compaction gets E = sum(evaluated) / N and R = sum(reused) / N. Totals are exact, placement and sizes are not.
"""
import glob, json, os, re, sys


def load(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def lines(path):
    out = []
    try:
        with open(path) as f:
            for l in f:
                l = l.strip()
                if l:
                    try:
                        out.append(json.loads(l))
                    except ValueError:
                        pass
    except OSError:
        pass
    return out


def place_compactions(turns, n, ev, reused, sys_prefix):
    """Indices (0-based turn index the compaction runs before) for n compactions; see the module text."""
    if n <= 0:
        return []
    marks = [i for i, t in enumerate(turns) if i > 0 and t["prompt"] <= 6][:n]
    after = (reused + ev) // n if n else 0

    def lengths(marks):
        out, L = [], 0
        ms = set(marks)
        for i, t in enumerate(turns):
            if i in ms:
                L = after
            out.append(L)          # context before the turn's prompt
            L += t["prompt"] + t["gen"]
        return out

    while len(marks) < n and len(marks) < len(turns) - 1:
        ls = lengths(marks)
        cand = [(ls[i], i) for i in range(1, len(turns)) if i not in marks]
        if not cand:
            break
        marks.append(max(cand)[1])
    return sorted(marks)


def main():
    args = sys.argv[1:]
    out_path, sys_prefix, job = None, 2152, None
    i = 0
    while i < len(args):
        if args[i] == "-o":
            out_path = args[i + 1]; i += 2
        elif args[i] == "--system-prefix":
            sys_prefix = int(args[i + 1]); i += 2
        else:
            job = args[i].rstrip("/"); i += 1
    if not job:
        sys.stderr.write(__doc__)
        return 2
    sessions = []
    for led_path in glob.glob(os.path.join(job, "serve", "ledger", "s*.turns.jsonl")):
        sid = os.path.basename(led_path)[:-len(".turns.jsonl")]
        led = load(os.path.join(job, "serve", "ledger", sid + ".json")) or {}
        ses = load(os.path.join(job, "serve", sid, "session.json")) or {}
        res = ses.get("result") or {}
        recs = [r for r in lines(led_path) if r.get("branch_id", "a1") == "a1"]
        recs.sort(key=lambda r: r["t_s"])
        if not recs:
            continue
        turns = [{"prompt": int(r["prompt"]), "gen": int(r["generated"]), "tool_s": 0.0, "end_s": round(float(r["t_s"]), 3)} for r in recs]
        # tool calls: each belongs to the last turn that ended at or before it started
        for call in ses.get("trace") or []:
            try:
                t, dur = float(call["t"]), float(call["dur_s"])
            except (KeyError, TypeError, ValueError):
                continue
            k = -1
            for j, tr in enumerate(turns):
                if tr["end_s"] <= t + 0.05:
                    k = j
            if k >= 0:
                turns[k]["tool_s"] += dur
        for tr in turns:
            tr["tool_s"] = round(tr["tool_s"], 3)
        events = [e for e in lines(os.path.join(job, "serve", "ledger", sid + ".events.jsonl")) if e.get("event") == "compaction" and e.get("agent", 1) == 1]
        if events:
            source = "events"
            for e in events:
                k = min(len(turns) - 1, max(0, int(e.get("turn", 0))))      # the event carries the turns finished so far
                c = turns[k].setdefault("compact", {"evaluated": 0, "reused": 0})
                c["evaluated"] += int(e.get("evaluated", 0))
                c["reused"] += int(e.get("reused", 0))
        else:
            source = "reconstructed"
            n = int(res.get("compactions") or 0)
            ev, ru = int(res.get("compact_evaluated") or 0), int(res.get("compact_reused") or 0)
            marks = place_compactions(turns, n, ev, ru, sys_prefix)
            for j, k in enumerate(marks):
                # integer split that keeps the sums exact
                turns[k]["compact"] = {"evaluated": ev * (j + 1) // len(marks) - ev * j // len(marks),
                                       "reused": ru * (j + 1) // len(marks) - ru * j // len(marks)}
        sessions.append({"_start_ms": int(led.get("started_unix_ms") or led.get("created_unix_ms") or 0), "_n": int(re.sub(r"\D", "", sid) or 0),
                         "compactions": source, "turns": turns})
    if not sessions:
        sys.stderr.write("no sessions found in %s\n" % job)
        return 1
    sessions.sort(key=lambda s: (s["_start_ms"], s["_n"]))
    t0 = sessions[0]["_start_ms"]
    for n, s in enumerate(sessions):
        s["id"] = "a%d" % (n + 1)
        s["start_s"] = round((s.pop("_start_ms") - t0) / 1000.0, 3)
        s.pop("_n")
    ref = {}
    b, a = load(os.path.join(job, "stats_before.json")), load(os.path.join(job, "stats_after.json"))
    if a:
        for k in ("uptime_s", "busy_s", "steps", "decode_steps", "decode_step_s", "batch_time_s", "decode_tokens", "prefill_tokens", "cached_tokens"):
            if k in a:
                ref[k] = round(a[k] - ((b or {}).get(k) or 0), 3)
    out = {"format": "housho-trace-1", "source_job": os.path.basename(job), "system_prefix": sys_prefix, "reference": ref,
           "totals": {"sessions": len(sessions), "turns": sum(len(s["turns"]) for s in sessions),
                      "gen": sum(t["gen"] for s in sessions for t in s["turns"]),
                      "prompt": sum(t["prompt"] for s in sessions for t in s["turns"]),
                      "compactions": sum(1 for s in sessions for t in s["turns"] if "compact" in t),
                      "compact_evaluated": sum(t["compact"]["evaluated"] for s in sessions for t in s["turns"] if "compact" in t),
                      "tool_s": round(sum(t["tool_s"] for s in sessions for t in s["turns"]), 1)},
           "sessions": [{"id": s["id"], "start_s": s["start_s"], "compactions": s["compactions"], "turns": s["turns"]} for s in sessions]}
    # one turn per line: readable diffs, small file
    parts = ['{"format": %s, "source_job": %s, "system_prefix": %d,' % (json.dumps(out["format"]), json.dumps(out["source_job"]), sys_prefix),
             ' "reference": %s,' % json.dumps(out["reference"]), ' "totals": %s,' % json.dumps(out["totals"]), ' "sessions": [']
    for si, s in enumerate(out["sessions"]):
        parts.append('  {"id": %s, "start_s": %s, "compactions": %s, "turns": [' % (json.dumps(s["id"]), s["start_s"], json.dumps(s["compactions"])))
        parts.extend("   %s%s" % (json.dumps(t), "," if ti + 1 < len(s["turns"]) else "") for ti, t in enumerate(s["turns"]))
        parts.append("  ]}%s" % ("," if si + 1 < len(out["sessions"]) else ""))
    parts.append(" ]}")
    text = "\n".join(parts) + "\n"
    json.loads(text)
    if out_path:
        with open(out_path, "w") as f:
            f.write(text)
        sys.stderr.write("%s: %s\n" % (out_path, json.dumps(out["totals"])))
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
