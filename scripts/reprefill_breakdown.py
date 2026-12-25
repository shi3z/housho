# Where prefill tokens go in saved real-agent runs (ledger counters of the lead agents). No GPU.
import json, glob, os, sys
root = os.path.expanduser('~/git/housho/results/official_benchmarks/dev_ladder_ledger')
runs = sys.argv[1:] or sorted(os.path.basename(p) for p in glob.glob(root + '/pilot_*') if os.path.isdir(p))
print('run ctx_limit compactions prefill_all initial tool_output compaction_evaluated compaction_reused strip fork other | re_prefill_share reuse_at_compaction evaluated_per_compaction generated_per_compaction')
T = {}
for run in runs:
    s = dict(c=0, pf=0, ini=0, tool=0, ce=0, cr=0, strip=0, fork=0, oth=0, gen=0); opt = None
    for lj in glob.glob(f'{root}/{run}/serve/ledger/s*.json'):
        for b in json.load(open(lj)).get('branches', []):
            c = b.get('counters', {})
            s['c'] += c.get('compactions', 0); s['ini'] += c.get('pf_initial', 0); s['tool'] += c.get('pf_tool', 0); s['ce'] += c.get('compact_evaluated', 0); s['cr'] += c.get('compact_reused', 0)
            s['strip'] += c.get('pf_strip', 0); s['fork'] += c.get('pf_fork', 0); s['oth'] += c.get('pf_other', 0) + c.get('pf_mem', 0); s['gen'] += c.get('generated_tokens', 0)
            s['pf'] += b.get('scheduler', {}).get('conversation', {}).get('prefill_tokens', 0)
    for sj in glob.glob(f'{root}/{run}/serve/s1/session.json'):
        o = json.load(open(sj)).get('options', {}); opt = {k: o.get(k) for k in ('context', 'n_ctx', 'ctx', 'compact_at', 'low_water', 'keep_tail') if k in o} or list(o.keys())
    if not s['pf']: continue
    re = s['ce'] + s['strip'] + s['fork']
    print(run, opt, s['c'], s['pf'], s['ini'], s['tool'], s['ce'], s['cr'], s['strip'], round(s['fork']), s['oth'], '|', f"{re / s['pf']:.3f}", f"{s['cr'] / max(1, s['ce'] + s['cr']):.3f}", round(s['ce'] / max(1, s['c'])), round(s['gen'] / max(1, s['c'])))
