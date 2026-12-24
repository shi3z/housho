import re, sys
from collections import defaultdict
for path in sys.argv[1:]:
    mat = None
    data = defaultdict(lambda: defaultdict(list))
    for line in open(path):
        m = re.match(r'==== (\S+):', line)
        if m: mat = m.group(1); continue
        m = re.match(r'\s+(\S+(?: -\S+)?)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)\s+(yes|NO|\(timing)', line)
        if m and mat:
            name, T, ms, tf = m.group(1), int(m.group(2)), float(m.group(3)), float(m.group(4))
            if re.search(r'/S\d+', name) or 'timing' in m.group(7): continue
            data[mat][T].append((ms, name, tf, m.group(7)))
    for mat in data:
        print(mat)
        for T in sorted(data[mat]):
            v = sorted(data[mat][T])
            ref = {n: ms for ms, n, tf, ok in v}
            print('  T%-5d' % T, ' | '.join('%s %.4f%s' % (n, ms, '' if ok == 'yes' or n.startswith(('cublas', 'scalar')) else ' NO!') for ms, n, tf, ok in v[:7]), ' || cublas %.4f' % ref.get('cublas16', 0), '(best %.1f TF)' % v[0][2])
