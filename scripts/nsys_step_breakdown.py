#!/usr/bin/env python3
"""Where the time of the captured decode steps goes, from an Nsight Systems export (sqlite).
   nsys_step_breakdown.py <profile.sqlite> <steps>
All figures are per step. The profiler adds host time to every API call, so the host figures here are upper bounds;
the run without the profiler gives the host enqueue time."""
import sqlite3, sys, collections
db = sqlite3.connect(sys.argv[1]); steps = int(sys.argv[2])
tables = {r[0] for r in db.execute("select name from sqlite_master where type='table'")}
def cols(t): return [r[1] for r in db.execute(f"pragma table_info({t})")]
ms = lambda ns: ns / steps / 1e6
K = "CUPTI_ACTIVITY_KIND_KERNEL"; R = "CUPTI_ACTIVITY_KIND_RUNTIME"; M = "CUPTI_ACTIVITY_KIND_MEMCPY"
if K not in tables: sys.exit(f"no kernel table; tables: {sorted(tables)}")
names = dict(db.execute("select id, value from StringIds"))
api = {}  # correlation id -> (start, end, name)
api_sum = collections.defaultdict(lambda: [0, 0])
if R in tables:
    for s, e, c, n in db.execute(f"select start, end, correlationId, nameId from {R}"):
        nm = names.get(n, str(n)).split("_v")[0]
        api[c] = (s, e, nm); api_sum[nm][0] += 1; api_sum[nm][1] += e - s
kern = list(db.execute(f"select start, end, correlationId, shortName from {K} order by start"))
mem = list(db.execute(f"select start, end, bytes, copyKind from {M} order by start")) if M in tables else []
acts = sorted([(s, e, c, 'k') for s, e, c, _ in kern] + [(s, e, None, 'm') for s, e, _, _ in mem])
t_first, t_last = acts[0][0], max(a[1] for a in acts)
busy = 0; idle_unissued = 0; idle_issued = 0; overlap = 0; prev_end = None; gaps = []
for s, e, c, kind in acts:
    if prev_end is not None:
        g = s - prev_end
        if g > 0:
            a = api.get(c)
            a0 = a[0] if a else s
            un = max(0, min(s, a0) - prev_end)      # the GPU was idle and the host had not started the call yet
            idle_unissued += un; idle_issued += g - un; gaps.append(g)
        else: overlap += -g
    busy += e - s; prev_end = max(prev_end or 0, e)
kt = sum(e - s for s, e, _, _ in kern); mt = sum(e - s for s, e, _, _ in mem)
print(f"steps {steps}  window_ms_per_step {ms(t_last - t_first):.3f}")
print(f"kernels_per_step {len(kern) / steps:.0f}  kernel_ms {ms(kt):.3f}  memcpy_ops_per_step {len(mem) / steps:.1f}  memcpy_ms {ms(mt):.3f}  memcpy_bytes_per_step {sum(m[2] for m in mem) / steps:.0f}")
print(f"gpu_idle_ms {ms(idle_unissued + idle_issued):.3f}  of which host_had_not_issued_ms {ms(idle_unissued):.3f}  issued_but_not_started_ms {ms(idle_issued):.3f}  gaps_per_step {len(gaps) / steps:.0f}")
if gaps:
    gs = sorted(gaps); print(f"gap_us median {gs[len(gs) // 2] / 1e3:.1f}  p90 {gs[int(len(gs) * .9)] / 1e3:.1f}  max {gs[-1] / 1e3:.1f}")
ds = sorted(e - s for s, e, _, _ in kern)
for lim in (5e3, 10e3, 20e3, 50e3):
    sel = [d for d in ds if d < lim]; print(f"kernels shorter than {lim / 1e3:.0f} us: {len(sel) / steps:.0f} per step, {ms(sum(sel)):.3f} ms")
print("API calls (host side, per step): name count ms")
for nm, (n, t) in sorted(api_sum.items(), key=lambda x: -x[1][1])[:12]: print(f"  {nm} {n / steps:.1f} {ms(t):.3f}")
by = collections.defaultdict(lambda: [0, 0])
for s, e, _, sn in kern: by[names.get(sn, str(sn))][0] += 1; by[names.get(sn, str(sn))][1] += e - s
print("kernels (per step): name count ms mean_us")
for nm, (n, t) in sorted(by.items(), key=lambda x: -x[1][1])[:40]: print(f"  {nm} {n / steps:.1f} {ms(t):.3f} {t / n / 1e3:.1f}")
