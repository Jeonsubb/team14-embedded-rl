import re, glob, os, collections
R = collections.defaultdict(dict)
for p in sorted(glob.glob('/tmp/rl_ana/f89/*_fold*.txt')):
    n = os.path.basename(p)[:-4]; key, kit = n.rsplit('_', 1)
    s = open(p, errors='replace').read()
    m = re.search(r'\[SIM\].*?큐브 시작 \(([-\d]+),([-+\d]+)\).*?복귀 후 \(([-\d]+),([-+\d]+)\) 목표안=(\w+)', s)
    t = re.search(r'\[SUCCESS\].*?정책 ([\d.]+)s', s)
    R[key][kit] = (m.group(5) == 'True' if m else None, float(t.group(1)) if t else None, m.group(1) + ',' + m.group(2) if m else '?')
ok = collections.Counter(); ts = collections.defaultdict(list)
for k in sorted(R):
    row = R[k]
    print(f"{k:8s} start {row.get('fold8', (0,0,'?'))[2]:>9s} | fold8 {row.get('fold8')} | fold9 {row.get('fold9')}")
    for kit, v in row.items():
        ok[kit] += bool(v[0]); 
        if v[1]: ts[kit].append(v[1])
import statistics
for kit in ('fold8', 'fold9'):
    print(kit, 'in goal after return', ok[kit], '/', sum(1 for k in R if kit in R[k]), '| SUCCESS stop time median', statistics.median(ts[kit]) if ts[kit] else None, 'n', len(ts[kit]))
