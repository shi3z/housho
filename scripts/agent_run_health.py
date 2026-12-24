#!/usr/bin/env python3
"""Health and fairness of one real-agent job (development measurement): what must be checked before the next larger stage.

usage: agent_run_health.py <job dir> [<hostload.txt>]

From trials.csv: exceptions by type, timeouts, per-trial generated tokens/s (generated tokens / agent seconds), task
completion time, Jain fairness index of the per-trial generation rate. From harbor.log / serve.log: inotify, address
pool and container start failures. From the host load samples (lines "<t> load a b c idle I memfree_gb M containers C"):
mean / max load, mean / min CPU idle, least memory available, most containers. Prints "ANOMALY: ..." lines; none = clean.
"""
import csv, os, re, sys

job = sys.argv[1]
rows = list(csv.DictReader(open(os.path.join(job, "trials.csv"))))
n = len(rows)
exc = {}
for r in rows:
    e = (r.get("exception") or "").strip()
    if e: exc[e] = exc.get(e, 0) + 1
solved = sum(1 for r in rows if (r.get("reward") or "0") not in ("", "0", "0.0"))
def f(r, k):
    try: return float(r.get(k) or 0)
    except ValueError: return 0.0
rate = [f(r, "generated_tokens") / f(r, "agent_s") for r in rows if f(r, "agent_s") > 0]
secs = sorted(f(r, "agent_s") for r in rows if f(r, "agent_s") > 0)
def pct(v, p): return v[min(len(v) - 1, int(p * (len(v) - 1) + 0.5))] if v else 0.0
jain = (sum(rate) ** 2 / (len(rate) * sum(x * x for x in rate))) if rate and sum(rate) > 0 else 0.0
rs = sorted(rate)
print("trials %d, solved %d, exceptions %s" % (n, solved, exc or "none"))
print("task completion time s: p50 %.0f p95 %.0f max %.0f; per-agent generated tok/s: p50 %.2f p95 %.2f min %.2f max %.2f; Jain index of the per-agent rate %.3f"
      % (pct(secs, 0.5), pct(secs, 0.95), secs[-1] if secs else 0, pct(rs, 0.5), pct(rs, 0.95), rs[0] if rs else 0, rs[-1] if rs else 0, jain))
anomalies = []
timeouts = sum(v for k, v in exc.items() if "Timeout" in k)
other = {k: v for k, v in exc.items() if "Timeout" not in k}
print("agent time-outs %d of %d (%.0f %%)" % (timeouts, n, 100.0 * timeouts / max(1, n)))
if other: anomalies.append("harness exceptions other than agent time-outs: %s" % other)
pat = {"inotify": r"inotify|too many open files|EMFILE|ENOSPC", "address pool": r"address pools? .*fully subnetted|could not find an available.*subnet|Pool overlaps",
       "container start": r"failed to (create|start) (container|network|shim)|Cannot start service|Error response from daemon|compose up.*(failed|error)"}
for name in ("harbor.log", "serve.log"):
    p = os.path.join(job, name)
    if not os.path.exists(p): continue
    text = open(p, errors="replace").read()
    for label, rx in pat.items():
        c = len(re.findall(rx, text, flags=re.I))
        if c: anomalies.append("%s: %d lines matching '%s' problems" % (name, c, label))
# trial-level logs of harbor (exceptions carry the daemon's message)
hits = {}
for root, _, files in os.walk(os.path.join(job, "harbor")):
    for fn in files:
        if not fn.endswith((".log", ".txt", ".json")) or os.path.getsize(os.path.join(root, fn)) > 4 << 20: continue
        try: text = open(os.path.join(root, fn), errors="replace").read()
        except OSError: continue
        for label, rx in pat.items():
            if re.search(rx, text, flags=re.I): hits[label] = hits.get(label, 0) + 1
for label, c in hits.items(): anomalies.append("trial files mentioning '%s' problems: %d" % (label, c))
if len(sys.argv) > 2 and os.path.exists(sys.argv[2]):
    L, I, M, C = [], [], [], []
    for line in open(sys.argv[2]):
        t = line.split()
        try:
            L.append(float(t[2])); I.append(float(t[t.index("idle") + 1]))
            if "memfree_gb" in t: M.append(float(t[t.index("memfree_gb") + 1]))
            if "containers" in t: C.append(int(t[t.index("containers") + 1]))
        except (ValueError, IndexError): pass
    if L:
        print("host (%d samples, 24 cores): loadavg(1m) mean %.1f max %.1f; CPU idle mean %.0f %% min %.0f %%; memory available min %s GB; containers max %s"
              % (len(L), sum(L) / len(L), max(L), sum(I) / len(I), min(I), ("%.1f" % min(M)) if M else "?", max(C) if C else "?"))
        if M and min(M) < 16: anomalies.append("host memory available fell to %.1f GB (< 16 GB)" % min(M))
        if sum(I) / len(I) < 10: anomalies.append("mean CPU idle %.0f %% (near 0)" % (sum(I) / len(I)))
        low = sum(1 for x in I if x < 5)
        if low > len(I) / 4: anomalies.append("CPU idle below 5 %% in %d of %d samples" % (low, len(I)))
for a in anomalies: print("ANOMALY: " + a)
if not anomalies: print("no anomaly by these checks")
