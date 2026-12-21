import sys, re, glob, os, numpy as np
for d in sys.argv[1:]:
    M = []; ok = 0; n = 0
    for f in sorted(glob.glob(os.path.join(d, "seed_*.txt"))):
        s = open(f, errors="replace").read(); n += 1
        m = re.search(r"정책 끝 \(([-\d]+),([+-]?\d+),([-\d]+)\) 목표안=(\w+) 중심만=(\w+) \| 복귀 후 \(([-\d]+),([+-]?\d+)\) 목표안=(\w+)", s)
        if not m: continue
        ex, ey = int(m.group(1)) - 390, int(m.group(2)); ok += m.group(4) == "True" and m.group(8) == "True"
        M.append(12.5 - max(abs(ex), abs(ey)))
    M = np.array(M)
    print(f"{os.path.basename(d):22s} 성공 {ok}/{n}  여유(중심 기준, 각도 무시) 중앙 {np.median(M):.1f} mm, <3mm {int((M<3).sum())}, <5mm {int((M<5).sum())}, <0 {int((M<0).sum())}")
