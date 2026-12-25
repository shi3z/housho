# Time split of real agent sessions from saved logs (no GPU): per session wall, LLM time, tool time; tool duration distribution;
# per-turn prompt/generated tokens; evictions and restores recorded by the scheduler.
import json, glob, os, sys, statistics as st
root = os.path.expanduser('~/git/housho/results/official_benchmarks/dev_ladder_ledger')
runs = sys.argv[1:] or sorted(os.path.basename(p) for p in glob.glob(root + '/pilot_*') if os.path.isdir(p))
def q(v, p): v = sorted(v); return v[min(len(v) - 1, int(p * len(v)))] if v else float('nan')
alld = []; tot = dict(wall=0, llm=0, tool=0, gpu_row=0, sessions=0, turns=0, gen=0, prompt=0, ev=0, rs=0, mem_wait=0)
print('run sessions wall_s llm_share tool_share other_share tool_calls tool_p50 p90 p99 max gen prompt')
for run in runs:
    w = l = t = 0.0; n = 0; durs = []; g = p = 0
    for sj in glob.glob(f'{root}/{run}/serve/s*/session.json'):
        try: d = json.load(open(sj))
        except Exception: continue
        r = d.get('result', {})
        if not r.get('wall_s'): continue
        n += 1; w += r['wall_s']; l += r.get('llm_s', 0); t += r.get('tool_s', 0)
        durs += [x.get('dur_s', 0) for x in d.get('trace', []) if 'dur_s' in x]
        g += r.get('generated_tokens', 0); p += r.get('prompt_tokens', 0)
        lj = f"{root}/{run}/serve/ledger/{d['id']}.json"
        if os.path.exists(lj):
            for b in json.load(open(lj)).get('branches', []):
                c = b.get('scheduler', {}).get('conversation', {})
                tot['ev'] += c.get('kv_evictions', 0); tot['rs'] += c.get('kv_restores', 0); tot['mem_wait'] += c.get('mem_waits', 0); tot['gpu_row'] += c.get('gpu_row_share_s', 0)
    if not n: continue
    alld += durs; tot['wall'] += w; tot['llm'] += l; tot['tool'] += t; tot['sessions'] += n; tot['gen'] += g; tot['prompt'] += p
    print(run, n, round(w), f'{l/w:.3f}', f'{t/w:.3f}', f'{1-(l+t)/w:.3f}', len(durs), f'{q(durs,.5):.2f}', f'{q(durs,.9):.2f}', f'{q(durs,.99):.1f}', f'{max(durs) if durs else 0:.1f}', g, p)
print('ALL sessions', tot['sessions'], 'wall_h', round(tot['wall'] / 3600, 2), 'llm_share', round(tot['llm'] / tot['wall'], 3), 'tool_share', round(tot['tool'] / tot['wall'], 3),
      'tool calls', len(alld), 'p50', round(q(alld, .5), 2), 'p90', round(q(alld, .9), 2), 'p99', round(q(alld, .99), 1), 'max', round(max(alld), 1),
      'share of tool time in calls >5s', round(sum(x for x in alld if x > 5) / max(1e-9, sum(alld)), 3), '>30s', round(sum(x for x in alld if x > 30) / max(1e-9, sum(alld)), 3),
      'calls >5s', sum(1 for x in alld if x > 5), 'kv_evictions', tot['ev'], 'restores', tot['rs'], 'mem_waits', tot['mem_wait'])
