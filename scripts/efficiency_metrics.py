#!/usr/bin/env python3
"""The tracked efficiency figures of finished runs, one row per run, from files the runs wrote (nothing is estimated).
usage: efficiency_metrics.py <results dir> [job name prefix ...]
solved / GPU-hour uses the wall time of the run with its verifier on the one GPU; solved / kWh the measured energy of the
1 Hz (0.5 s) power log; total tok/s the generated tokens over that wall time. A missing value is printed as '-'."""
import csv, glob, json, os, sys
root = sys.argv[1].rstrip('/'); pre = sys.argv[2:]
def j(p):
    try: return json.load(open(p))
    except Exception: return {}
print('run,solved,tasks,generated,wall_s,total_tok_s,solved_per_gpu_hour,solved_per_M_generated,energy_wh,solved_per_kwh,re_prefill_share,thermally_limited_share,temp_c_busy,tool_calls,own_checks,sessions_max_concurrent')
for d in sorted(glob.glob(root + '/*/')):
    job = os.path.basename(d.rstrip('/'))
    if pre and not any(job.startswith(p) for p in pre): continue
    s = j(d + 'summary.json'); t = j(d + 'telemetry_summary.json')
    if not s: continue
    solved, gen, wall, wh = s.get('solved'), s.get('generated_tokens'), t.get('duration_s'), t.get('energy_wh', s.get('energy_wh'))
    pf = re = tools = checks = 0; known = False
    for lj in glob.glob(d + 'serve/ledger/s*.json'):
        for b in j(lj).get('branches', []):
            c = b.get('counters', {}); known = True
            pf += b.get('scheduler', {}).get('conversation', {}).get('prefill_tokens', 0)
            re += c.get('compact_evaluated', 0) + c.get('pf_strip', 0) + c.get('pf_fork', 0); tools += c.get('tool_calls', 0)
    for sj in glob.glob(d + 'serve/s*/session.json'):
        r = j(sj).get('result', {}); checks += len(r.get('tests', [])) if isinstance(r.get('tests'), list) else r.get('test_runs', 0) or 0
    thr = t.get('by_throttle_reason', {}); n = t.get('samples') or 0
    lim = sum(v.get('share', 0) for k, v in thr.items() if 'thermal' in k.lower() and isinstance(v, dict)) if thr else None
    f = lambda v, d=2: '-' if v is None else (f'{v:.{d}f}' if isinstance(v, float) else str(v))
    print(','.join([job, f(solved), f(s.get('trials')), f(gen), f(wall, 0), f(gen / wall if gen and wall else None, 1), f(solved * 3600 / wall if wall and solved is not None else None),
                    f(solved * 1e6 / gen if gen and solved is not None else None), f(wh, 1), f(solved * 1000 / wh if wh and solved is not None else None),
                    f(re / pf if known and pf else None, 3), f(lim, 3), f((t.get('busy') or {}).get('temp_c'), 1), f(tools if known else None), f(checks or None), f(s.get('trials'))]))
