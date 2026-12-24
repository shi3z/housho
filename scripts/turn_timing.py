#!/usr/bin/env python3
"""What a load job's logs say about prompt evaluation against generation, without per-step data.

usage: turn_timing.py <job dir> [more job dirs] [--pure-decode A_MS:B_MS]   (default 37.3:1.79, the fit of the pure
       decode step times 51.6 / 65.0 / 94.5 ms at 8 / 16 / 32 rows)

Reads stats_before/after.json, serve/ledger/s*.json and s*.turns.jsonl, serve/s*/session.json (only "t" and "dur_s" of
the tool trace and the result counters) and serve/telemetry.csv. Prints one block per job. Every figure is marked:
  MEASURED       a counter or a difference of logged timestamps
  RECONSTRUCTED  arithmetic on logged values under a stated assumption
  ESTIMATED      comes out of a model (given)

Turn timing. The turn record is written when a turn ENDS; the tool calls that follow carry their start and duration.
  start(k)  = end(k-1) + tool time after turn k-1 (first turn: 0, the session start)      RECONSTRUCTED
  T(k)      = end(k) - start(k): rebuild (if a compaction ran before the turn), queueing, prompt evaluation, generation
  TPOT      = batch_time_s / decoding rows: sum over steps of (step time x decoding rows) over the decoding rows,
              the mean time between two tokens of an agent                                  MEASURED (job mean)
  TTFT(k)   = T(k) - (generated(k) - 1) * TPOT, not below 0                                 RECONSTRUCTED
              (per turn the error is generated(k) x the deviation of that turn's step times from the job mean; a
              regression T = a + b * prompt + c * generated over the turns is printed as a check of TPOT)
Agents with prompt work pending: sampled every 0.5 s of the job, a session counts as "prompt pending" from start(k)
to start(k) + TTFT(k), as "generating" from there to end(k), as "tool" otherwise.           RECONSTRUCTED
"""
import csv, glob, json, os, sys


def load(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def pct(v, p):
    if not v:
        return float("nan")
    v = sorted(v)
    return v[min(len(v) - 1, int(p * len(v)))]


def lstsq3(rows, y):
    # normal equations for 3 unknowns, no numpy needed
    n = 3
    A = [[sum(r[i] * r[j] for r in rows) for j in range(n)] for i in range(n)]
    b = [sum(r[i] * yy for r, yy in zip(rows, y)) for i in range(n)]
    for i in range(n):
        piv = max(range(i, n), key=lambda k: abs(A[k][i]))
        A[i], A[piv], b[i], b[piv] = A[piv], A[i], b[piv], b[i]
        if abs(A[i][i]) < 1e-12:
            return None
        for k in range(i + 1, n):
            f = A[k][i] / A[i][i]
            for j in range(i, n):
                A[k][j] -= f * A[i][j]
            b[k] -= f * b[i]
    x = [0.0] * n
    for i in reversed(range(n)):
        x[i] = (b[i] - sum(A[i][j] * x[j] for j in range(i + 1, n))) / A[i][i]
    return x


def job_report(job, a_ms, b_ms):
    name = os.path.basename(job.rstrip("/"))
    sb, sa = load(os.path.join(job, "stats_before.json")) or {}, load(os.path.join(job, "stats_after.json"))
    if not sa:
        print("%s: no stats_after.json" % name)
        return
    d = lambda k: sa.get(k, 0) - sb.get(k, 0)
    n_turn_all = sum(1 for f in glob.glob(os.path.join(job, "serve", "ledger", "s*.turns.jsonl")) for l in open(f) if l.strip())
    tpot = d("batch_time_s") / max(1, d("decode_tokens") - n_turn_all)
    sessions = []
    for led_path in sorted(glob.glob(os.path.join(job, "serve", "ledger", "s*.turns.jsonl"))):
        sid = os.path.basename(led_path)[:-len(".turns.jsonl")]
        led = load(os.path.join(job, "serve", "ledger", sid + ".json")) or {}
        ses = load(os.path.join(job, "serve", sid, "session.json")) or {}
        turns = sorted((json.loads(l) for l in open(led_path) if l.strip()), key=lambda r: r["t_s"])
        tool = [0.0] * len(turns)
        for call in ses.get("trace") or []:
            k = -1
            for j, t in enumerate(turns):
                if t["t_s"] <= call["t"] + 0.05:
                    k = j
            if k >= 0:
                tool[k] += call["dur_s"]
        sessions.append({"t0": (led.get("started_unix_ms") or 0) / 1000.0, "turns": turns, "tool": tool, "res": ses.get("result") or {}})
    T, P, G, TTFT, first_ttft, phases = [], [], [], [], [], []
    for s in sessions:
        prev_end, prev_tool = 0.0, 0.0
        for k, t in enumerate(s["turns"]):
            start = prev_end + prev_tool
            dur = max(0.0, t["t_s"] - start)
            ttft = max(0.0, dur - max(0, t["generated"] - 1) * tpot)
            T.append(dur); P.append(t["prompt"] - t.get("prompt_cached", 0)); G.append(t["generated"]); TTFT.append(ttft)
            if k == 0:
                first_ttft.append(ttft)
            phases.append((s["t0"] + start, s["t0"] + start + ttft, s["t0"] + t["t_s"]))
            prev_end, prev_tool = t["t_s"], s["tool"][k]
    n_turn = len(T)
    drows = d("decode_tokens") - n_turn
    print("== %s: %d sessions, %d turns, wall %.0f s" % (name, len(sessions), n_turn, d("uptime_s")))
    print("MEASURED       steps %d (with decoding rows %d), busy %.1f s, %.1f ms per step, decoding rows per step %.2f (time-weighted %.2f), prompt rows per step %.1f" % (
        d("steps"), d("decode_steps"), d("busy_s"), 1e3 * d("busy_s") / max(1, d("steps")), drows / max(1, d("steps")), d("batch_time_s") / max(1e-9, d("busy_s")),
        d("prefill_tokens") / max(1, d("steps"))))
    print("MEASURED       generated %.1f tok/s, prompt %.1f tok/s over wall; prompt per generated %.2f" % (
        d("decode_tokens") / d("uptime_s"), d("prefill_tokens") / d("uptime_s"), d("prefill_tokens") / max(1, d("decode_tokens"))))
    print("MEASURED       TPOT %.1f ms per generated token (token-weighted); mean time of a step with decoding rows %.1f ms" % (
        tpot * 1e3, 1e3 * d("decode_step_s") / max(1, d("decode_steps"))))
    fit = lstsq3([(1.0, p, g) for p, g in zip(P, G)], T)
    if fit:
        res = [t - (fit[0] + fit[1] * p + fit[2] * g) for t, p, g in zip(T, P, G)]
        rms = (sum(r * r for r in res) / len(res)) ** 0.5
        print("ESTIMATED      turn time = %.2f s + %.2f ms x prompt + %.1f ms x generated (least squares over turns, rms residual %.1f s; rebuilds are inside the constant)" % (
            fit[0], fit[1] * 1e3, fit[2] * 1e3, rms))
    print("RECONSTRUCTED  turn time T: p50 %.1f  p90 %.1f  p99 %.1f s" % (pct(T, .5), pct(T, .9), pct(T, .99)))
    print("RECONSTRUCTED  TTFT per turn (T - (generated - 1) x TPOT): p50 %.2f  p90 %.1f  p99 %.1f s; first turns p50 %.1f s; share of turn time %.0f%%" % (
        pct(TTFT, .5), pct(TTFT, .9), pct(TTFT, .99), pct(first_ttft, .5), 100 * sum(TTFT) / max(1e-9, sum(T))))
    later = [p for s in sessions for t in s["turns"][1:] for p in [t["prompt"]]]
    print("MEASURED       new prompt tokens per turn (after the first): p50 %d  p90 %d  p99 %d  max %d; mean %.0f; share of turns under 256: %.0f%%, of their tokens: %.0f%%" % (
        pct(later, .5), pct(later, .9), pct(later, .99), max(later or [0]), sum(later) / max(1, len(later)),
        100 * sum(1 for p in later if p < 256) / max(1, len(later)), 100 * sum(p for p in later if p < 256) / max(1, sum(later))))
    gens = [g for g in G]
    print("MEASURED       generated tokens per turn: p50 %d  p90 %d  p99 %d; mean %.0f" % (pct(gens, .5), pct(gens, .9), pct(gens, .99), sum(gens) / max(1, len(gens))))
    nc = sum(int(s["res"].get("compactions") or 0) for s in sessions)
    ce = sum(int(s["res"].get("compact_evaluated") or 0) for s in sessions)
    rs = sum(float(s["res"].get("rebuild_s") or 0) for s in sessions)
    if nc:
        print("MEASURED       compaction rebuilds: %d, %.0f tokens evaluated each on average (%.0f%% of all prompt rows), %.1f s each, %.2f ms per token while others run" % (
            nc, ce / nc, 100 * ce / max(1, d("prefill_tokens")), rs / nc, 1e3 * rs / max(1, ce)))
    # phases sampled every 0.5 s
    if phases:
        t_lo, t_hi = min(p[0] for p in phases), max(p[2] for p in phases)
        n = int((t_hi - t_lo) / 0.5) + 1
        pre, gen = [0] * n, [0] * n
        for a, b, c in phases:
            for i in range(int((a - t_lo) / 0.5), min(n, int((b - t_lo) / 0.5) + 1)):
                pre[i] += 1
            for i in range(int((b - t_lo) / 0.5) + 1, min(n, int((c - t_lo) / 0.5) + 1)):
                gen[i] += 1
        print("RECONSTRUCTED  agents with prompt work pending: mean %.2f  p50 %d  p90 %d  max %d; share of time with at least one: %.0f%%, with two or more: %.0f%%" % (
            sum(pre) / n, pct(pre, .5), pct(pre, .9), max(pre), 100 * sum(1 for x in pre if x > 0) / n, 100 * sum(1 for x in pre if x > 1) / n))
        print("RECONSTRUCTED  agents generating: mean %.2f  p50 %d  p90 %d  max %d" % (sum(gen) / n, pct(gen, .5), pct(gen, .9), max(gen)))
    # decode stall
    base = (a_ms * d("decode_steps") + b_ms * drows) / 1e3
    extra = d("decode_step_s") - base
    c_ms = 1e3 * (d("busy_s") - (a_ms * d("steps") + b_ms * drows) / 1e3) / max(1, d("prefill_tokens"))
    print("ESTIMATED      model step = %.1f ms + %.2f ms x decoding rows + c x prompt rows: c = %.2f ms per prompt row in this job" % (a_ms, b_ms, c_ms))
    print("ESTIMATED      decode stall: %.0f s of the %.0f s in steps with decoding rows is beyond their pure-decode time (%.0f%%): %.1f ms per generated token on a "
          "pure-decode %.1f ms; a step with 1,024 prompt rows holds every decoding agent for about %.1f s" % (
              extra, d("decode_step_s"), 100 * extra / max(1e-9, d("decode_step_s")), 1e3 * extra / max(1, d("decode_steps")),
              1e3 * base / max(1, d("decode_steps")), 1.024 * c_ms))
    try:
        rows = list(csv.DictReader(open(os.path.join(job, "serve", "telemetry.csv"))))
        busy = [r for r in rows if float(r.get("gpu_util") or 0) >= 50]
        zero = [r for r in busy if float(r.get("tok_s") or 0) == 0]
        print("MEASURED       0.5 s telemetry samples with the GPU busy and no token generated: %d of %d (%.1f%%)" % (len(zero), len(busy), 100 * len(zero) / max(1, len(busy))))
    except (OSError, ValueError, KeyError):
        pass
    print()


def main():
    args = sys.argv[1:]
    a_ms, b_ms, jobs = 37.3, 1.79, []
    i = 0
    while i < len(args):
        if args[i] == "--pure-decode":
            a_ms, b_ms = (float(x) for x in args[i + 1].split(":")); i += 2
        else:
            jobs.append(args[i]); i += 1
    if not jobs:
        sys.stderr.write(__doc__)
        return 2
    for j in jobs:
        job_report(j, a_ms, b_ms)
    return 0


if __name__ == "__main__":
    sys.exit(main())
