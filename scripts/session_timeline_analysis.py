#!/usr/bin/env python3
"""Discarded tokens by cause and compaction events, reconstructed from a job's saved timelines.

usage: session_timeline_analysis.py <job dir>      writes <job dir>/timeline_analysis.{json,md}
Sources: serve/s*/session.json (the runtime's counters, exact) and serve/s*/memory/segments.log (every answer, tool
call and result with its time; deliberation is not stored). The runtime does not log a compaction as an event, so
the events are reconstructed and each value is marked exact or estimated:
  * discarded tokens: the total and the number of cut-off turns are exact; a cut-off turn's size is estimated from
    its duration and the agent's own token rate; what is left after the cut-off turns is the turn in progress when
    the budget ended (the only other discarding path that occurred: repeated calls were 0, no fork, no cancel).
  * compactions: count, tokens evaluated and reused are exact per task. A stall rebuild comes after 12 turns in a row
    without a file change or a test result; those points are found by replaying the timeline. The context length
    before a rebuild is estimated from the characters added since the last one."""
import glob, json, os, struct, sys
KINDS = ["user", "assistant", "tool_call", "tool_result", "plan", "decision", "file_change", "error", "test_result", "agent_message", "note", "mem_view"]
HDR = struct.Struct("<IBiiQdI")
def read(path):
    data = open(path, "rb").read(); off = 0; out = []
    while off + HDR.size <= len(data):
        magic, kind, agent, task, cause, t, n = HDR.unpack_from(data, off)
        if magic != 0x47455348 or off + HDR.size + n > len(data): break
        out.append({"kind": KINDS[kind], "t": t, "text": data[off + HDR.size: off + HDR.size + n].decode("utf-8", "replace")}); off += HDR.size + n
    return out
job = sys.argv[1]; tasks = []
for sd in sorted(glob.glob(os.path.join(job, "serve", "s*"))):
    if not os.path.exists(sd + "/session.json"): continue
    sj = json.load(open(sd + "/session.json")); r = sj["result"]; segs = read(sd + "/memory/segments.log")
    if not segs: continue
    t0 = segs[0]["t"]; wall = float(r.get("wall_s") or 1); gen = float(r.get("generated_tokens") or 0); rate = gen / max(1.0, float(r.get("llm_s") or wall))
    stall_turns = int(sj.get("options", {}).get("stall_turns", 12)); budget = int(sj.get("options", {}).get("context_budget", 12000))
    # turns: an answer segment and what follows it until the next answer
    turns = []; prev_t = t0
    for i, s in enumerate(segs):
        if s["kind"] != "assistant": continue
        j = i + 1; kinds = []; chars_in = 0
        while j < len(segs) and segs[j]["kind"] != "assistant":
            kinds.append(segs[j]["kind"]); chars_in += len(segs[j]["text"]) if segs[j]["kind"] in ("tool_result", "user", "agent_message") else 0; j += 1
        turns.append({"t": s["t"] - t0, "dur": s["t"] - prev_t, "answer_chars": len(s["text"]), "calls": kinds.count("tool_call"), "in_chars": chars_in,
                      "progress": "file_change" in kinds or "test_result" in kinds, "open_call": s["text"].count("<tool_call>") > s["text"].count("</tool_call>"),
                      "bad_call": sum(1 for q in segs[i + 1:j] if q["kind"] == "tool_result" and (q["text"].startswith("error: unknown tool") or q["text"].startswith("error: ") and "needs the parameter" in q["text"]))})
        prev_t = s["t"]
    cut = [t for t in turns if t["calls"] == 0 and t is not turns[-1]] + ([turns[-1]] if turns and turns[-1]["calls"] == 0 and int(r.get("cutoffs") or 0) > len([t for t in turns[:-1] if t["calls"] == 0]) else [])
    cut = cut[:int(r.get("cutoffs") or 0)] if int(r.get("cutoffs") or 0) < len(cut) else cut
    est = [min(t["dur"] * rate, 7100.0) for t in cut]
    disc = float(r.get("tok_discard") or 0)
    scale = min(1.0, disc / sum(est)) if sum(est) > 0 else 0.0
    cut_tok = sum(est) * scale
    ev_cut = [{"at_s": round(t["t"]), "turn_seconds": round(t["dur"]), "estimated_tokens": round(e * scale), "kind": "tool call cut by the output limit" if t["open_call"] else "reply cut by the output limit before any tool call"} for t, e in zip(cut, est)]
    # stall replay
    since = 0; stall_at = []; added = 0; ctx_est = []
    for k, t in enumerate(turns):
        added += t["answer_chars"] + t["in_chars"]
        since = 0 if t["progress"] else since + 1
        if since >= stall_turns: stall_at.append({"turn": k + 1, "at_s": round(t["t"]), "chars_since_last_rebuild": added}); since = 0; added = 0
    tasks.append({"session": os.path.basename(sd), "task": segs[0]["text"][:60].replace("\n", " "), "generated_tokens": int(gen), "turns": len(turns),
                  "discarded_tokens_exact": int(disc), "cutoff_turns_exact": int(r.get("cutoffs") or 0), "cutoff_events": ev_cut, "discarded_in_cutoff_turns_est": round(cut_tok),
                  "discarded_in_last_turn_at_budget_est": round(disc - cut_tok), "repeated_calls_exact": int(r.get("repeat_calls") or 0),
                  "malformed_tool_calls": sum(t["bad_call"] for t in turns), "think_closed_by_runtime_exact": int(r.get("think_closes") or 0),
                  "compactions_exact": int(r.get("compactions") or 0), "stall_rebuilds_exact": int(r.get("stalls") or 0),
                  "full_context_compactions": int(r.get("compactions") or 0) - int(r.get("stalls") or 0), "stall_points_replayed": stall_at,
                  "compact_evaluated_exact": int(r.get("compact_evaluated") or 0), "compact_reused_exact": int(r.get("compact_reused") or 0), "rebuild_s_exact": round(float(r.get("rebuild_s") or 0), 1),
                  "context_budget_at_end": r.get("context_budget"), "context_budget_option": budget, "prompt_tokens_lead_exact": int(r.get("lead_prompt_tokens") or 0),
                  "rereads_after_paging_out_exact": int(r.get("rereads") or 0), "reread_chars": int(r.get("reread_chars") or 0), "memory_calls": int(r.get("mem_calls") or 0),
                  "model_s": round(float(r.get("llm_s") or 0)), "tool_s": round(float(r.get("exec_s") or 0)), "wall_s": round(wall)})
json.dump(tasks, open(os.path.join(job, "timeline_analysis.json"), "w"), indent=1)
keys = ["generated_tokens", "turns", "discarded_tokens_exact", "cutoff_turns_exact", "discarded_in_cutoff_turns_est", "discarded_in_last_turn_at_budget_est", "repeated_calls_exact", "malformed_tool_calls",
        "think_closed_by_runtime_exact", "compactions_exact", "stall_rebuilds_exact", "full_context_compactions", "compact_evaluated_exact", "compact_reused_exact", "rebuild_s_exact",
        "prompt_tokens_lead_exact", "rereads_after_paging_out_exact", "memory_calls", "model_s", "tool_s"]
L = ["| Quantity | " + " | ".join(t["session"] for t in tasks) + " | all |", "|---|" + "---|" * (len(tasks) + 1)]
L.append("| task | " + " | ".join(t["task"][:28] for t in tasks) + " | |")
for k in keys: L.append(f"| {k} | " + " | ".join(str(t[k]) for t in tasks) + f" | {round(sum(float(t[k]) for t in tasks))} |")
L.append("\nCut-off turns:")
for t in tasks:
    for e in t["cutoff_events"]: L.append(f"- {t['session']} at {e['at_s']} s: {e['kind']}, turn of {e['turn_seconds']} s, about {e['estimated_tokens']} tokens")
L.append("\nStall points found by replay (12 turns without a file change or test result):")
for t in tasks:
    for e in t["stall_points_replayed"]: L.append(f"- {t['session']} turn {e['turn']} at {e['at_s']} s, {e['chars_since_last_rebuild']} characters of answers and tool output since the last rebuild (about {round(e['chars_since_last_rebuild']/3.3)} tokens, deliberation not included)")
open(os.path.join(job, "timeline_analysis.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))
