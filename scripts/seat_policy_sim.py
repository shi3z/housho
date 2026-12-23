#!/usr/bin/env python3
"""Offline simulation of seat policies from saved real-agent logs. No GPU. A MODEL, not a measurement.

Workload: lead-agent turns of saved pilot sessions (prompt tokens, generated tokens per turn from serve/ledger/s*.turns.jsonl,
tool durations between turns from serve/s*/session.json trace). N agents replay sessions drawn in a fixed order.
GPU model (coefficients measured on this machine, context 8,192, no throttling):
  step time = 39.5 ms + 1.71 ms per decoding row + 0.94 ms per prefill token (at most 1,024 prefill tokens per step)
Memory model: K contexts fit on the GPU. Bringing a context back costs RESTORE s for that context; a seat is free EVICT s after
its occupant was told to leave (transfers run beside the steps, as in the engine). Values measured at 32,768 positions.
Policies:
  A  no rotation: a context that needs a seat takes the least recently used context that is not in a turn (waiting for a tool);
     an active context is put out only when the head of the queue has waited 60 s (the engine's bound)
  B  A + fixed quantum: an active context that generated >= 64 tokens since seated may be put out when somebody waits
  C  tool-aware: only contexts that have been waiting for a tool for >= THETA s are put out (longest wait first); short tool
     calls keep their seat; an active context only after 60 s as in A
  D  C + dynamic quantum: an active context may be put out when the head has waited > WMAX s and the active one has run at
     least q tokens, q chosen so that the transfer cost is at most 10 % of the run time it interrupts
"""
import json, glob, os, sys, random, heapq
ROOT = os.path.expanduser('~/git/housho/results/official_benchmarks/dev_ladder_ledger')
def load(runs):
    out = []
    for run in runs:
        for sj in sorted(glob.glob(f'{ROOT}/{run}/serve/s*/session.json')):
            d = json.load(open(sj)); tj = f"{ROOT}/{run}/serve/ledger/{d['id']}.turns.jsonl"
            if not os.path.exists(tj): continue
            turns = [json.loads(l) for l in open(tj)]; turns = [t for t in turns if t.get('branch_id') == 'a1']
            tools = sorted((x['t'], x.get('dur_s', 0.0)) for x in d.get('trace', []) if 't' in x)
            seq = []
            for i, t in enumerate(turns):
                end = t['t_s']; nxt = turns[i + 1]['t_s'] if i + 1 < len(turns) else 1e18
                seq.append((max(1, t['prompt']), max(1, t['generated']), sum(dur for (tt, dur) in tools if end - 1e-6 <= tt < nxt - 1e-6)))
            if len(seq) >= 5: out.append(seq)
    return out
def sim(sessions, N, K, policy, T=1800.0, evict=0.21, restore=0.053, theta=1.0, wmax=10.0, quantum=64, seed=1):
    rng = random.Random(seed); order = list(range(len(sessions))); rng.shuffle(order)
    A = []
    for i in range(N):
        A.append(dict(i=i, s=sessions[order[i % len(order)]], k=0, p=0, g=0, state='new', res=False, ready_at=0.0, idle_since=0.0, wait_since=None,
                      run_tok=0, gen=0, pre=0, last_tok=0.0, max_gap=0.0, first=None, restores=0, evictions=0, wasted=0))
    def start_turn(a, now):
        if a['k'] >= len(a['s']): a['k'] = 0                      # the session starts again (keeps the load constant)
        a['p'], a['g'], _ = a['s'][a['k']]; a['state'] = 'want'; a['wait_since'] = now
    for a in A: start_turn(a, 0.0)
    now = 0.0; busy = 0.0; free_at = []                           # times at which a seat becomes free after an eviction
    n_res = 0; evs = rs = 0; maxwait = 0.0; short_ev = 0
    q_dyn = max(quantum, int((evict + restore) / 0.10 / 0.045))    # tokens: transfer cost <= 10 % of the interrupted run (45 ms per token alone)
    while now < T:
        # tools that ended
        for a in A:
            if a['state'] == 'tool' and now >= a['ready_at']: a['k'] += 1; start_turn(a, now)
        # seating
        waiting = sorted((a for a in A if a['state'] == 'want'), key=lambda a: a['wait_since'])
        pending = len([t for t in free_at if t > now])
        for a in waiting:
            if a['res']:
                a['state'] = 'run'; a['run_tok'] = 0; a['wait_since'] = None; continue
            if n_res + pending < K:                                # a free seat
                n_res += 1; a['res'] = True
                if a['first'] is not None or a['gen'] or a['pre']: a['restores'] += 1; rs += 1; a['state'] = 'coming'; a['ready_at'] = now + restore
                else: a['state'] = 'run'; a['run_tok'] = 0
                continue
            waited = now - a['wait_since']
            idle = [v for v in A if v['res'] and v['state'] == 'tool']
            act = [v for v in A if v['res'] and v['state'] == 'run']
            v = None
            if policy in 'AB' and idle: v = min(idle, key=lambda v: v['idle_since'])
            if policy in 'CD':
                el = [v2 for v2 in idle if now - v2['idle_since'] >= theta]
                if el: v = min(el, key=lambda v: v['idle_since'])
                elif idle and waited >= theta: v = min(idle, key=lambda v: v['idle_since'])
            if v is None and act:
                if policy == 'B': cand = [x for x in act if x['run_tok'] >= quantum]
                elif policy == 'D': cand = [x for x in act if x['run_tok'] >= q_dyn] if waited > wmax else []
                else: cand = []
                if not cand and waited > 60.0: cand = act
                if cand: v = max(cand, key=lambda x: x['run_tok'])
            if v is None: continue
            if v['state'] == 'tool' and v['ready_at'] - now < 1.0: short_ev += 1
            if v['state'] == 'run': v['state'] = 'want'; v['wait_since'] = now
            v['res'] = False; v['evictions'] += 1; evs += 1; n_res -= 1
            heapq.heappush(free_at, now + evict); pending += 1
        while free_at and free_at[0] <= now: heapq.heappop(free_at)
        for a in A:
            if a['state'] == 'coming' and now >= a['ready_at']: a['state'] = 'run'; a['run_tok'] = 0; a['wait_since'] = None
        run = [a for a in A if a['state'] == 'run']
        for a in A:
            if a['state'] == 'want': maxwait = max(maxwait, now - a['wait_since'])
        if not run:
            nxt = [a['ready_at'] for a in A if a['state'] in ('tool', 'coming')] + [t for t in free_at if t > now]
            now = min(nxt) if nxt else now + 0.05; continue
        dec = [a for a in run if a['p'] == 0]; budget = 1024; c = 0
        for a in run:
            if a['p'] > 0 and budget > 0:
                n = min(a['p'], budget); a['p'] -= n; budget -= n; c += n; a['pre'] += n
        dt = 0.0395 + 0.00171 * len(dec) + 0.00094 * c; now += dt; busy += dt
        for a in dec:
            a['g'] -= 1; a['gen'] += 1; a['run_tok'] += 1
            if a['first'] is None: a['first'] = now
            a['max_gap'] = max(a['max_gap'], now - a['last_tok']); a['last_tok'] = now
            if a['g'] <= 0:
                a['state'] = 'tool'; a['idle_since'] = now; a['ready_at'] = now + a['s'][a['k']][2]
    for a in A: a['max_gap'] = max(a['max_gap'], T - a['last_tok'])
    gen = sum(a['gen'] for a in A)
    return dict(policy=policy, N=N, K=K, tok_s=gen / T, min_agent_tok_s=min(a['gen'] for a in A) / T, max_gap_s=max(a['max_gap'] for a in A), max_seat_wait_s=maxwait,
                evictions=evs, restores=rs, evict_of_tool_under_1s=short_ev, gpu_busy=busy / T, no_token=sum(1 for a in A if a['gen'] == 0),
                transfer_s=evs * evict + rs * restore)
if __name__ == '__main__':
    runs = sys.argv[1].split(','); sessions = load(runs)
    print(f'# {len(sessions)} sessions from {runs}; model only')
    print('load N K policy tok_s min_agent_tok_s max_token_gap_s max_seat_wait_s evictions restores evict_short_tool gpu_busy no_token transfer_s')
    for (ev, rs_, label) in ((0.21, 0.053, 'ctx32k'), (0.42, 0.106, 'ctx64k')):
        for N, K in ((16, 7), (32, 7), (32, 14), (64, 14), (64, 7)):
            for pol in 'ABCD':
                r = [sim(sessions, N, K, pol, evict=ev, restore=rs_, seed=s) for s in (1, 2, 3)]
                m = lambda k: sum(x[k] for x in r) / len(r)
                print(label, N, K, pol, f"{m('tok_s'):.1f} {m('min_agent_tok_s'):.2f} {max(x['max_gap_s'] for x in r):.0f} {max(x['max_seat_wait_s'] for x in r):.0f} {m('evictions'):.0f} {m('restores'):.0f} {m('evict_of_tool_under_1s'):.0f} {m('gpu_busy'):.3f} {m('no_token'):.1f} {m('transfer_s'):.0f}")
