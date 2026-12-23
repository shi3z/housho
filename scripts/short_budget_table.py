#!/usr/bin/env python3
"""Thinking-budget conditions of one arm side by side, per run and per task, from files the runs wrote.
usage: short_budget_table.py <results dir> <tag> COND[=jobdir,jobdir...] ...     e.g.  ... _tok20k T128 T512 T3000
Default job directories of a condition: pilot_think_<COND><tag> and pilot_think_<COND><tag>_r2.
Per run: solved, generated and thinking tokens, tool calls, check commands, prompt tokens evaluated again, wall time,
solved per GPU-hour / per million generated tokens / per kWh, share of the run with the clock thermally limited.
Per task: reward in each run of each condition and the session time of the solved ones.
Missing values are printed as '-', never as 0. A reward the harness did not record is 'missing', neither solved nor failed.
'check commands' is a count of shell commands in the session trace that look like a test or check run (pattern below):
a heuristic over the agent's own commands, not the verifier. 'time of solved' is the length of the session of a solved
task (when the solution existed inside the session is not recorded)."""
import csv, glob, json, os, re, sys
root, tag = sys.argv[1].rstrip('/'), sys.argv[2]
CHECK = re.compile(r'\b(pytest|unittest|make\s+(test|check)|ctest|cargo\s+test|go\s+test|npm\s+(run\s+)?test|dune\s+(test|runtest)|\./?run_tests?\S*|tox|diff\s|cmp\s|md5sum|sha256sum)\b|test_\w+\.(py|sh)|_test\.(py|sh|go)')
def j(p):
    try: return json.load(open(p))
    except Exception: return {}
def num(x):
    try: return float(x)
    except Exception: return None
conds = []
for a in sys.argv[3:]:
    c, _, jobs = a.partition('=')
    conds.append((c, jobs.split(',') if jobs else [f'pilot_think_{c}{tag}', f'pilot_think_{c}{tag}_r2']))
runs = []; tasks = {}
for c, jobs in conds:
    for job in jobs:
        d = f'{root}/{job}'
        if not os.path.exists(d + '/trials.csv'): continue
        rows = list(csv.DictReader(open(d + '/trials.csv'))); t = j(d + '/telemetry_summary.json')
        checks = {}
        for sj in glob.glob(d + '/serve/s*/session.json'):
            s = j(sj); tid = (s.get('options') or {}).get('task_id')
            checks[tid] = sum(1 for x in s.get('trace', []) if CHECK.search(x.get('command', '') or ''))
        solved = sum(1 for r in rows if num(r['reward']) == 1.0); missing = sum(1 for r in rows if num(r['reward']) is None)
        S = lambda k: sum(num(r.get(k)) or 0 for r in rows)
        wall, wh = t.get('duration_s'), t.get('energy_wh'); gen = S('generated_tokens'); pf = S('led_prefill'); re_ = S('led_pf_re_compaction') + S('led_pf_re_strip') + S('led_pf_re_fork')
        lim = t.get('thermally_limited_share', (t.get('by_throttle_reason', {}).get('sw_thermal', {}) or {}).get('share'))
        runs.append((c, job, solved, missing, len(rows), gen, S('think_tokens'), S('tool_calls'), sum(checks.values()) if checks else None, re_, pf, wall, wh, lim,
                     [num(r['agent_s']) for r in rows if num(r['reward']) == 1.0]))
        for r in rows:
            tasks.setdefault(r['task'], {}).setdefault(c, []).append(('missing' if num(r['reward']) is None else int(num(r['reward'])), num(r['agent_s']), checks.get(r['task'])))
f = lambda v, p='{:.2f}': '-' if v is None else p.format(v)
print('condition,run,solved,missing,tasks,generated,thinking,tool_calls,check_commands,re_prefill_tokens,re_prefill_share,wall_s,total_tok_s,solved_per_gpu_hour,solved_per_M_generated,solved_per_kwh,thermally_limited_share,mean_session_s_of_solved')
for c, job, solved, missing, n, gen, th, tools, chk, re_, pf, wall, wh, lim, ts in runs:
    print(','.join([c, job, str(solved), str(missing), str(n), f(gen, '{:.0f}'), f(th, '{:.0f}'), f(tools, '{:.0f}'), f(chk, '{:.0f}'), f(re_, '{:.0f}'), f(re_ / pf if pf else None, '{:.3f}'), f(wall, '{:.0f}'),
                    f(gen / wall if wall else None, '{:.1f}'), f(solved * 3600 / wall if wall else None), f(solved * 1e6 / gen if gen else None), f(solved * 1000 / wh if wh else None), f(lim, '{:.3f}'),
                    f(sum(ts) / len(ts) if ts else None, '{:.0f}')]))
print()
print('task,' + ','.join(c for c, _ in conds) + '   (per run: reward:session seconds)')
for task in sorted(tasks):
    print(task + ',' + ','.join(' '.join(f'{r}:{f(s, "{:.0f}")}' for r, s, _ in tasks[task].get(c, [])) or '-' for c, _ in conds))
print()
print('condition,runs,solved_total,task_runs,tasks_solved_in_every_run,tasks_solved_in_some_run')
for c, _ in conds:
    per = [tasks[t].get(c, []) for t in tasks]; nr = max((len(p) for p in per), default=0)
    print(','.join([c, str(nr), str(sum(1 for p in per for r, _, _ in p if r == 1)), str(sum(len(p) for p in per)), str(sum(1 for p in per if p and all(r == 1 for r, _, _ in p))), str(sum(1 for p in per if any(r == 1 for r, _, _ in p)))]))
