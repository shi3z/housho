import re,sys,collections
# per tensor and T: best tc variant of the default arithmetic (no /S), scalar, cublas; also best /rp and best /S
for path in sys.argv[1:]:
    tensor=None; data=collections.defaultdict(dict); bad=[]
    for l in open(path):
        m=re.match(r'==== (\S+):',l)
        if m: tensor=m.group(1); continue
        m=re.match(r'\s+(\S+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)\s+(.*)',l)
        if m and tensor:
            v,T,ms,tf=m.group(1),int(m.group(2)),float(m.group(3)),float(m.group(4))
            data[(tensor,T)][v]=(ms,tf)
            if m.group(7).startswith('NO') and not v.startswith('cublas'): bad.append((tensor,v,T))
    cur=None
    for (tensor,T),d in data.items():
        if tensor!=cur:
            cur=tensor; print('\n'+tensor); print('%5s | %-9s | %-9s | %-26s | %-24s | %-24s | %s'%('T','scalar','cublas16','best tc (default sum)','best /rp','best /S (experimental)','dispatch-relevant others'))
        def best(f):
            c=[(ms,tf,v) for v,(ms,tf) in d.items() if f(v)]
            return min(c) if c else None
        def fmt(b): return '%s %.3fms %.1fTF'%(b[2],b[0],b[1]) if b else '-'
        tc=lambda v: v not in('scalar','cublas16') and '/S' not in v and '/rp' not in v and ' -' not in v
        b=best(tc); r=best(lambda v:'/rp' in v); s=best(lambda v:'/S' in v)
        sc=d.get('scalar'); cb=d.get('cublas16')
        others=' '.join('%s=%.3f'%(v,d[v][0]) for v in sorted(d) if tc(v) and d[v][0]<=1.15*b[0] and v!=b[2]) if b else ''
        print('%5d | %-9s | %-9s | %-26s | %-24s | %-24s | %s'%(T,'%.1fTF'%sc[1] if sc else '-','%.1fTF'%cb[1] if cb else '-',fmt(b),fmt(r),fmt(s),others))
    print('batch-dependent results:',bad if bad else 'none')
