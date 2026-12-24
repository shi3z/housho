#!/usr/bin/env python3
"""Tables of docs/tool-dedup-study.md from the aggregates of scripts/tool_dedup_census.py.
  scripts/tool_dedup_report.py results/tool-dedup > results/tool-dedup/tables.md
"""
import collections
import json
import os
import sys

D = sys.argv[1] if len(sys.argv) > 1 else "results/tool-dedup"
MS = (1.06, 1.21)            # ms per prompt row, hot (docs/muse-glimmer-status.md 4.5)


def add(a, b):
    for k, v in b.items():
        if isinstance(v, dict):
            add(a.setdefault(k, {}), v)
        elif isinstance(v, list):
            a[k] = [x + y for x, y in zip(a.get(k, [0] * len(v)), v)]
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            a[k] = a.get(k, 0) + v


def p(x, y):
    return "%.1f %%" % (100.0 * x / y) if y else "-"


def n(x):
    return "{:,}".format(int(round(x)))


sets = {}
for name in ("muse", "old_load", "old_forks"):
    f = os.path.join(D, name + ".census.json")
    if os.path.exists(f):
        sets[name] = json.load(open(f))

print("## A. Per run (MEASURED unless marked)\n")
print("| set | run | sessions | relay calls | tool s | % of agent wall | read-only calls (s) | model calls | repeats in session: all / identical / identical with the earlier result still in context | policy hits TTL inf (s) EST | result tokens p50 / p90 / p99 / max | results: share of evaluated prompt rows |")
print("|---|---|---:|---:|---:|---:|---:|---:|---|---:|---|---:|")
tot = {}
for name, d in sets.items():
    A = tot.setdefault(name, {})
    for J in d["jobs"]:
        add(A, {k: v for k, v in J.items() if k != "job"})
        R, M, T = J["relay"], J["model"], J["tokens"]
        dd = M["dup_within_session"]
        ident = sum(v for k, v in dd.items() if "_same" in k)
        inview = sum(v for k, v in dd.items() if k.endswith("_same_in_view"))
        known = "" if name == "muse" else " (compactions not logged)"
        pol = R["policy"]["ttl_inf"]
        print("| %s | %s | %d | %s | %s | %s | %s (%s) | %s | %d / %d / %d%s | %d (%.1f) | %d / %d / %d / %d | %s |" % (
            name, J["job"], J["sessions"], n(R["entries"]), n(R["seconds"]), p(R["seconds"], J["agent_wall_s"]), n(R["read_only"][0]), n(R["read_only"][1]), n(M["calls"]),
            dd.get("all", 0), ident, inview, known, pol["hits"], pol["hit_s"], T["p50"], T["p90"], T["p99"], T["max"], p(T["measured_pf_tool_plus_mem"], J["prompt_rows_evaluated"])))

print("\n## B. Per set\n")
for name, A in tot.items():
    R, M, T, S, F = A["relay"], A["model"], A["tokens"], A.get("siblings", {}), A.get("rereads_diff", {})
    al = sets[name]["tokens_all"]
    print("### %s (%d sessions, %d runs; tokenizer: %s)\n" % (name, A["sessions"], len(sets[name]["jobs"]), sets[name]["tokenizer"]))
    print("- agent wall %s s (sum over sessions), sum of run walls %s s; generated %s; prompt rows evaluated %s (new %s, again after compaction %s)" % (
        n(A["agent_wall_s"]), n(A["run_wall_s"]), n(A["generated_tokens"]), n(A["prompt_rows_evaluated"]), n(A["prompt_new"] - A["prompt_new_cached"]), n(A["prompt_rebuild"])))
    print("- relay: %s calls, %s s = %s of agent wall; read-only by allowlist %s calls (%s) / %s s (%s of tool s); side-effecting or unknown %s calls / %s s" % (
        n(R["entries"]), n(R["seconds"]), p(R["seconds"], A["agent_wall_s"]), n(R["read_only"][0]), p(R["read_only"][0], R["entries"]), n(R["read_only"][1]), p(R["read_only"][1], R["seconds"]),
        n(R["side_effect_or_unknown"][0]), n(R["side_effect_or_unknown"][1])))
    print("- relay by kind, calls (s): " + ", ".join("%s %s (%s)" % (k, n(v[0]), n(v[1])) for k, v in sorted(R["by_kind"].items())))
    dw, ds = R["dup_within_session"], R["dup_within_session_s"]
    print("- relay repeats within a session (same sandbox, same string): read-only same output %s (%s s), read-only different output %s, side-effecting same %s, different %s; issued by the runtime itself %s, by the model %s; overlapping in time %s (overlapping pairs of any two calls in a session: %s)" % (
        n(dw.get("ro_same", 0)), n(ds.get("ro_same", 0)), n(dw.get("ro_diff", 0)), n(dw.get("se_same", 0)), n(dw.get("se_diff", 0)), n(dw.get("internal", 0)), n(dw.get("model_run", 0)),
        n(dw.get("simultaneous", 0)), n(R["overlapping_pairs_within_session"])))
    print("- policy replay (EST): " + "; ".join("TTL %s: %s hits, %.1f s, coalesced %s, stale %s" % (k[4:], n(v["hits"]), v["hit_s"], n(v["coalesced"]), n(v["stale"])) for k, v in R["policy"].items()) +
          "; lookups %s, invalidations %s" % (n(R["policy"]["ttl_inf"]["lookups"]), n(R["policy"]["ttl_inf"]["invalidations"])))
    X, xs, xc = R["across_sessions"], R["across_sessions_s"], R["across_sessions_class"]
    print("- relay, string also issued by ANOTHER session of the run (separate trial containers; not shareable): %s calls (%s s), same output %s, read-only and same output %s (%s s), of those overlapping in time %s; by form: %s" % (
        n(X.get("calls", 0)), n(xs.get("calls", 0)), n(X.get("same_output", 0)), n(X.get("ro_same_output", 0)), n(xs.get("ro_same_output", 0)), n(X.get("simultaneous_ro_same", 0)),
        ", ".join("%s %d" % kv for kv in sorted(xc.items()))))
    print("- model calls: %s; by tool: %s; read-only %s, in-process memory tools %s, side-effecting or unknown %s; `run`: %s read-only / %s not" % (
        n(M["calls"]), ", ".join("%s %d" % kv for kv in sorted(M["by_tool"].items(), key=lambda kv: -kv[1])), n(M["by_ro"].get("ro", 0)), n(M["by_ro"].get("mem", 0)), n(M["by_ro"].get("se", 0)), n(M["run_ro"]), n(M["run_se"])))
    print("- model repeats within a session (same tool, same arguments), calls / tokens shown / tool s: " + "; ".join(
        "%s %d / %s / %.1f" % (k, v, n(M["dup_within_session_tokens"].get(k, 0)), M["dup_within_session_s"].get(k, 0)) for k, v in sorted(M["dup_within_session"].items()) if k != "all"))
    xm = M["across_sessions"]
    print("- model calls also made by another session of the run: %s (same complete output %s; %s of them in a session of the SAME task), tokens %s (same output %s)" % (
        n(xm.get("calls", 0)), n(xm.get("same_output", 0)), n(xm.get("same_task", 0)), n(xm.get("tokens", 0)), n(xm.get("tokens_same_output", 0))))
    ev = T["measured_pf_tool_plus_mem"]
    print("- result tokens as shown (%s calls): p50 %d, p90 %d, p99 %d, max %d, mean %.0f, sum %s; MEASURED as new prefill %s = %s of new prefill, %s of all evaluated prompt rows; GPU time of them at %.2f-%.2f ms per row: %s-%s s = %s-%s of the sum of run walls (EST)" % (
        n(al["calls"]), al["p50"], al["p90"], al["p99"], al["max"], al["mean"], n(al["sum"]), n(ev), p(ev, A["prompt_new"]), p(ev, A["prompt_rows_evaluated"]), MS[0], MS[1],
        n(ev * MS[0] / 1000), n(ev * MS[1] / 1000), p(ev * MS[0] / 1000, A["run_wall_s"]), p(ev * MS[1] / 1000, A["run_wall_s"])))
    print("- by size, calls (share of result tokens): " + ", ".join("%s: %s (%s)" % (k, n(v), p(al["hist_tokens"][k], al["sum"])) for k, v in al["hist"].items()) +
          "; largest 1 %% of calls: %.1f %% of result tokens, largest 10 %%: %.1f %%" % (100 * al["top1pct_share"], 100 * al["top10pct_share"]))
    print("- cut by the 6,000-byte limit: %s of %s results (%s), %s bytes not shown; by class, calls / tokens: %s" % (
        n(T["cut_by_6000_byte_limit"]), n(T["calls"]), p(T["cut_by_6000_byte_limit"], T["calls"]), n(T["bytes_hidden_by_cut"]),
        ", ".join("%s %s / %s" % (k, n(v[0]), n(v[1])) for k, v in sorted(T["by_class"].items(), key=lambda kv: -kv[1][1]))))
    L = T["large_over_1024"]
    print("- results over 1,024 tokens: %s (%s tokens); within the next 8 calls a narrowing read of the same target (grep / head / tail / sed -n / offset) with less than half the output: %s (%s); the same call again: %s; a mem_read: %s; mem_read calls in total %s on %s cut results" % (
        n(L.get("large", 0)), n(L.get("large_tokens", 0)), n(L.get("followed_by_narrowing", 0)), p(L.get("followed_by_narrowing", 0), L.get("large", 0)), n(L.get("same_call_again", 0)), n(L.get("mem_read_after", 0)),
        n(L.get("mem_read_calls", 0)), n(L.get("cut_results", 0))))
    scale = ev / max(1, al["sum"])
    for lim, v in T["stub_replay"].items():
        for tag, suf in (("all tools", ""), ("without read_file", "_no_read_file")):
            saved = (v["shown_tokens" + suf] - v["stub_tokens" + suf]) * scale
            print("- stub replay (ARITHMETIC), threshold %s, %s: %s results replaced, %s prompt rows less (scaled by the evaluated share %.3f) = %s of evaluated prompt rows, %s-%s s GPU = %s-%s of run wall" % (
                lim, tag, n(v["replaced" + suf]), n(saved), scale, p(saved, A["prompt_rows_evaluated"]), n(saved * MS[0] / 1000), n(saved * MS[1] / 1000),
                p(saved * MS[0] / 1000, A["run_wall_s"]), p(saved * MS[1] / 1000, A["run_wall_s"])))
    if F:
        print("- repeated reads, same agent, same arguments (diff / 'unchanged' bound, EST): " + ", ".join("%s %s" % (k, n(v)) for k, v in sorted(F.items())))
    if S and S.get("sessions_with_forks"):
        sec = S["seconds"]
        print("- thought-fork siblings: %s sessions with forks, %s forks, %s branch calls (%s s), read-only %s; same command (branch path normalised) as a sibling of the same fork: %s (%s s); read-only with the same output %s (%s s, %s bytes shown at most); of those before any side-effecting command of the two branches %s (%s s), before any side-effecting command of ANY sibling %s (%s s); overlapping in time %s; runtime-issued: stamps %s, file reads %s" % (
            n(S["sessions_with_forks"]), n(S["forks"]), n(S["branch_calls"]), n(sec["branch_calls"]), n(S["branch_ro"]), n(S["sibling_dup"]), n(sec["sibling_dup"]), n(S["sibling_dup_ro_same"]), n(sec["sibling_dup_ro_same"]),
            n(S["sibling_dup_ro_same_bytes"]), n(S.get("sibling_dup_ro_same_branch_clean", 0)), n(sec.get("sibling_dup_ro_same_branch_clean", 0)), n(S.get("sibling_dup_ro_same_container_clean", 0)),
            n(sec.get("sibling_dup_ro_same_container_clean", 0)), n(S.get("sibling_dup_ro_simultaneous", 0)), n(S.get("internal_fs_stamp", 0)), n(S.get("internal_fs_read", 0))))
    print()
