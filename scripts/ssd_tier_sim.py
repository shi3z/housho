#!/usr/bin/env python3
"""SSD tier under 256 logical agents: swap slot or store for dormant contexts? Offline, from saved real-agent logs.
A MODEL, not a measurement. No GPU.

Workload: lead-agent turns of the saved pilot sessions (time of the model per turn, tool time between turns), replayed by N
agents on 32 seats: a turn needs its recorded model time times 2.5 (a step of 32 rows takes about 2.5 times a step of
one), a seated agent that has run QUANTUM s gives its seat to the queue (first in, first out). An agent's context
(recurrent state + positional pages of L positions) is in memory (GPU or pinned host RAM, C contexts fit) or in the file;
it must be in memory while seated. Two uses of the file:
  swap     every runnable agent takes its turn in the queue; if its context is in the file, the context that has been
           off a seat longest goes to the file to make room
  swap_far as swap, but the victim is the context whose next seat is furthest away (the last in the queue) instead of
           the one off a seat longest, which under first-in-first-out seating is the next to be seated
  dormant  a context goes to the file only after its agent has waited for a tool for 30 s or more; an agent whose
           context is in the file gets a seat when memory has room or such a victim exists (it is passed over until
           then), or after it has waited 300 s (then as swap: nobody waits for ever)
Rates measured on this machine (results/native_cuda/vcm3_state_run1, vcm2): file write 1.24-2.90 GiB/s (2.0 used), file
read 6.27 GiB/s. Whole contexts are written each time (upper bound: unchanged pages would not have to be written again).
Reported per capacity: file round trips per agent-hour, bytes and time by kind (state / positional pages), what an agent
waits for a read, the waiting for a seat, and the seat time used (the throughput of the model)."""
import json, glob, os, sys, random, heapq
ROOT = os.path.expanduser('~/git/housho/results/official_benchmarks/dev_ladder_ledger')
STATE = 58.6 / 1024; POS = 64 * 12 * 2304 / 64 / 2**30          # GiB
W, R = 2.0, 6.27
def load(runs):
    out = []
    for run in runs:
        for sj in sorted(glob.glob(f'{ROOT}/{run}/serve/s*/session.json')):
            d = json.load(open(sj)); tj = f"{ROOT}/{run}/serve/ledger/{d['id']}.turns.jsonl"
            if not os.path.exists(tj): continue
            turns = [json.loads(l) for l in open(tj)]; turns = [t for t in turns if t.get('branch_id') == 'a1']
            tools = sorted((x['t'], x.get('dur_s', 0.0)) for x in d.get('trace', []) if 't' in x)
            seq = []; prev = 0.0
            for i, t in enumerate(turns):
                end = t['t_s']; nxt = turns[i + 1]['t_s'] if i + 1 < len(turns) else end
                tool = sum(dur for (tt, dur) in tools if end - 1e-6 <= tt < nxt - 1e-6)
                seq.append((max(0.05, end - prev - 0.0), tool)); prev = end + tool
            if len(seq) >= 5: out.append(seq)
    return out
def sim(S, N, C, L, policy, T=7200.0, seed=1, seats=32, quantum=6.0, dt=0.5, tau=30.0, wmax=300.0):
    rng = random.Random(seed); order = list(range(len(S))); rng.shuffle(order)
    kv = L * POS
    A = [dict(i=i, s=S[order[i % len(order)]], k=rng.randrange(8), mem=i < C, state='tool', ready=rng.random() * 5, idle_since=-1e9, off_since=0.0, rem=0.0, run=0.0, q_since=0.0) for i in range(N)]
    queue = []; seated = []
    st = dict(trips=0, w_state=0.0, w_kv=0.0, r_state=0.0, r_kv=0.0, read_wait=0.0, vic_tool=0, vic_other=0, seat_s=0.0, turns=0, qwait=[], forced=0)
    in_mem = sum(a['mem'] for a in A); now = 0.0
    while now < T:
        for a in A:
            if a['state'] == 'tool' and now >= a['ready']:
                m, tl = a['s'][a['k'] % len(a['s'])]; a['k'] += 1
                a['rem'] = m * 2.5; a['tool'] = tl; a['state'] = 'queue'; a['q_since'] = now; queue.append(a)
        for a in list(seated):
            a['rem'] -= dt; a['run'] += dt; st['seat_s'] += dt
            if a['rem'] <= 0:
                seated.remove(a); a['state'] = 'tool'; a['ready'] = now + a['tool']; a['idle_since'] = now; a['off_since'] = now; st['turns'] += 1
            elif a['run'] >= quantum and queue:
                seated.remove(a); a['state'] = 'queue'; a['q_since'] = now; a['off_since'] = now; queue.append(a)
        for a in list(queue):
            if len(seated) >= seats: break
            if not a['mem']:
                if in_mem >= C:
                    cand = [b for b in A if b['mem'] and b['state'] != 'seat' and b is not a]
                    tool_long = [b for b in cand if b['state'] == 'tool' and now - b['idle_since'] >= tau]
                    if policy == 'dormant':
                        if tool_long: pool = tool_long
                        elif now - a['q_since'] >= wmax: pool = cand; st['forced'] += 1
                        else: continue
                    else: pool = cand
                    if not pool: continue
                    if policy == 'swap_far':     # the context whose next seat is furthest away: last in the queue, else the latest to start a tool
                        inq = [b for b in pool if b['state'] == 'queue']
                        v = max(inq, key=lambda b: queue.index(b)) if inq else max(pool, key=lambda b: b['off_since'])
                    else: v = min(pool, key=lambda b: b['off_since'])
                    v['mem'] = False; in_mem -= 1
                    st['w_state'] += STATE; st['w_kv'] += kv
                    if v in tool_long: st['vic_tool'] += 1
                    else: st['vic_other'] += 1
                a['mem'] = True; in_mem += 1; st['trips'] += 1; st['r_state'] += STATE; st['r_kv'] += kv
                rw = (STATE + kv) / R; a['rem'] += rw; st['read_wait'] += rw
            queue.remove(a); seated.append(a); a['state'] = 'seat'; a['run'] = 0.0; st['qwait'].append(now - a['q_since'])
        now += dt
    return st
if __name__ == '__main__':
    runs = sys.argv[1:] or ['pilot_think_T512', 'pilot_think_T512_r2', 'pilot_D_2', 'pilot_D_3', 'pilot_think_AIR', 'pilot_think_AIRI']
    S = load(runs); N = 256
    print(f'# sessions {len(S)} from {" ".join(runs)}; {N} agents, 32 seats, 2 h simulated; MODEL, not a measurement')
    print('positions contexts_in_memory memory_GiB policy turns seat_use trips_per_agent_hour state_GiB_w kv_GiB_w state_GiB_r kv_GiB_r write_s_state write_s_kv read_s_state read_s_kv '
          'victims_tool_30s victims_other forced_after_300s seat_wait_mean_s seat_wait_p99_s seat_wait_max_s')
    for L in (12000, 32768):
        per = STATE + L * POS
        for C in (48, 64, 96, 128, 192, 256):
            for policy in ('swap', 'swap_far', 'dormant'):
                if C == 256 and policy != 'swap': continue
                st = sim(S, N, C, L, policy)
                q = sorted(st['qwait']); pq = lambda p: q[int(p * (len(q) - 1))] if q else 0.0
                print(L, C, f'{C * per:.0f}', policy, st['turns'], f"{st['seat_s'] / 7200 / 32:.3f}", f"{st['trips'] / N / 2:.1f}", f"{st['w_state']:.0f}", f"{st['w_kv']:.0f}", f"{st['r_state']:.0f}", f"{st['r_kv']:.0f}",
                      f"{st['w_state'] / W:.0f}", f"{st['w_kv'] / W:.0f}", f"{st['r_state'] / R:.0f}", f"{st['r_kv'] / R:.0f}", st['vic_tool'], st['vic_other'], st['forced'],
                      f"{sum(q) / max(1, len(q)):.1f}", f'{pq(0.99):.0f}', f'{max(q or [0]):.0f}')
