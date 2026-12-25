# Per kernel: SASS instruction counts, loads/stores to thread-local memory (LDL/STL), shared (LDS/STS), global (LDG/STG),
# Tensor Core (HMMA), and the frame the kernel reserves on the local stack (first "IADD3 R1, R1, -0x.."). Static; no counters.
import re, subprocess, sys
for path in sys.argv[1:]:
    name = None; rows = {}
    for line in open(path, errors='replace'):
        m = re.match(r'\s*Function : (\S+)', line)
        if m:
            name = m.group(1); rows[name] = dict(n=0, LDL=0, STL=0, LDS=0, STS=0, LDG=0, STG=0, HMMA=0, frame=0); continue
        if name is None: continue
        m = re.match(r'\s*/\*[0-9a-f]+\*/\s+([A-Z0-9_.]+)\s*(.*?);', line)
        if not m: continue
        op, args = m.group(1), m.group(2); r = rows[name]; r['n'] += 1
        base = op.split('.')[0]
        if base in r: r[base] += 1
        if base == 'IADD3' and r['frame'] == 0:
            f = re.match(r'R1, R1, -0x([0-9a-f]+)', args)
            if f: r['frame'] = int(f.group(1), 16)
    for k, r in rows.items():
        try: d = subprocess.run(['c++filt', k], capture_output=True, text=True).stdout.strip().replace('(anonymous namespace)::','').split('(')[0].split('::')[-1]
        except Exception: d = k
        print(f"{d:34s} instr {r['n']:5d} local_frame_B {r['frame']:5d} LDL {r['LDL']:3d} STL {r['STL']:3d} LDS {r['LDS']:3d} STS {r['STS']:3d} LDG {r['LDG']:3d} STG {r['STG']:3d} HMMA {r['HMMA']:3d}")
