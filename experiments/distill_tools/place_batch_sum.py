import sys, re, glob, os, numpy as np
d, tag = sys.argv[1], sys.argv[2]
ok = 0; n = 0; P = []; fails = []; ts = []; err = 0
for f in sorted(glob.glob(os.path.join(d, "seed_*.txt"))):
    s = open(f, errors="replace").read(); n += 1
    if "Traceback" in s: err += 1
    m = re.search(r"큐브 시작 \(([-\d]+),([+-]?\d+)\) \| 정책 끝 \(([-\d]+),([+-]?\d+),([-\d]+)\) 목표안=(\w+) 중심만=(\w+) \| 복귀 후 \(([-\d]+),([+-]?\d+)\) 목표안=(\w+)", s)
    if not m: fails.append((os.path.basename(f), "noparse")); continue
    sx, sy, ex, ey, ez, ing, cen, rx, ry, ring = m.groups()
    good = ing == "True" and ring == "True"; ok += good
    if cen == "True" or ing == "True": P.append((int(ex) - 390, int(ey)))
    if not good: fails.append((os.path.basename(f), f"start({sx},{sy}) end({ex},{ey},{ez}) in={ing} cen={cen} ret={ring}"))
    t = re.search(r"\[SUCCESS\].*?(\d+\.\d+)\s*s", s)
P = np.array(P) if P else np.zeros((0, 2))
print(f"[{tag}] 성공 {ok}/{n} (err {err}) | 놓은 위치 {len(P)}회 dx 평균 {P[:,0].mean() if len(P) else 0:+.1f} sd {P[:,0].std() if len(P) else 0:.1f}, dy 평균 {P[:,1].mean() if len(P) else 0:+.1f} sd {P[:,1].std() if len(P) else 0:.1f}")
for x in fails: print("   ", *x)
