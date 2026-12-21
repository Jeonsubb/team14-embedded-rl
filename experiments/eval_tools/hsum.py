import re, glob, os, sys, statistics as st
def load(d, kit):
    R = {}
    for p in sorted(glob.glob(f'{d}/*_{kit}.txt')):
        s = open(p, errors='replace').read(); k = os.path.basename(p).rsplit('_', 1)[0]
        m = re.search(r'정책 끝 \(([-\d]+),([-+\d]+),([-\d]+)\) 목표안=(\w+) 중심만=(\w+) \| 복귀 후 \(([-\d]+),([-+\d]+)\) 목표안=(\w+)', s)
        t = re.search(r'\[SUCCESS\].*?정책 ([\d.]+)s', s)
        if m: R[k] = dict(dx=float(m.group(1)) - 390, dy=float(m.group(2)), ok=m.group(8) == 'True', cen=m.group(5) == 'True', t=float(t.group(1)) if t else None)
    return R
base = None
for arg in sys.argv[1:]:
    d, kit = arg.split(':'); R = load(d, kit)
    near = [v for v in R.values() if abs(v['dx']) < 25 and abs(v['dy']) < 25]
    ts = [v['t'] for v in R.values() if v['t']]
    print(f"{arg:28s} n={len(R)} in-goal {sum(v['ok'] for v in R.values())} center-in {sum(v['cen'] for v in R.values())} | dx med {st.median([v['dx'] for v in near]):+.1f} | dy mean {st.mean([v['dy'] for v in near]):+.1f} | |off|>10: {sum(1 for v in near if (v['dx']**2+v['dy']**2)**.5 > 10)} | t med {st.median(ts):.1f}")
    if base is None: base = R
    else: print('   vs first, changed:', [(k, base[k]['ok'], R[k]['ok']) for k in sorted(R) if k in base and base[k]['ok'] != R[k]['ok']])
