"""12-12 저녁: 하네스 로그의 정책 끝 큐브 위치(목표 390,0 기준) 통계. 사용: harness_place.py <접두어>..."""
import sys, glob, re, numpy as np
for pre in sys.argv[1:]:
    P = []
    for f in sorted(glob.glob(pre + "*/*.txt")):
        s = open(f, encoding="utf-8", errors="replace").read()
        m = re.search(r"정책 끝 \(([-0-9.]+),([-+0-9.]+),([-0-9.]+)\) 목표안=(\w+)", s)
        if m: P.append((float(m.group(1)) - 390, float(m.group(2)), m.group(4) == "True"))
    P = np.array([(a, b) for a, b, _ in P]); A = np.abs(P)
    near = P[np.max(A, axis=1) < 40]
    print(f"{pre.split('/')[-1]}*: {len(P)}회, 목표 근처 {len(near)}회 dx 평균 {near[:,0].mean():+.1f} sd {near[:,0].std():.1f} | dy 평균 {near[:,1].mean():+.1f} sd {near[:,1].std():.1f} | |d|>10mm {np.sum(np.max(np.abs(near),axis=1)>10)}회")
