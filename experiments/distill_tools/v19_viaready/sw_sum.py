"""12-19: 쓸기 진단 요약. 사용: sw_sum.py map.jsonl [...]  (자리 묶음: 오른쪽 y<=-45, 가운데, 왼쪽 y>=45)"""
import sys, json, numpy as np
for fn in sys.argv[1:]:
    R = [json.loads(l) for l in open(fn)]
    print(f"== {fn.split('/')[-1]} 전체 A {sum(r['A'] for r in R)}/{len(R)}")
    groups = {"right(y<=-45)": lambda p: p[1] <= -0.044, "right30": lambda p: -0.031 <= p[1] <= -0.029, "mid(|y|<=0)": lambda p: abs(p[1]) < 0.001, "left(y>=30)": lambda p: p[1] >= 0.029}
    for g, f in groups.items():
        S = [r for r in R if r["pt"] is not None and f(r["pt"])]
        if not S: continue
        em = np.array([r["sw"]["emax"] for r in S]); vm = np.array([r["sw"]["vmax"] for r in S]); ov = np.array([r["sw"]["over"] for r in S])
        pu = np.array([r["sw"]["push"] for r in S])
        print(f"  {g:14s} n{len(S):3d} A {sum(r['A'] for r in S):3d} | 낮은(<45mm) 어긋남 중앙 {np.median(em):5.1f} 90% {np.quantile(em,0.9):5.1f} mm, >15mm {np.mean(em>15)*100:4.0f}% "
              f"| 옆속도 중앙 {np.median(vm):4.0f} 90% {np.quantile(vm,0.9):4.0f} mm/s | 패드가 큐브 위 낮게 {np.mean(ov>0)*100:4.0f}% (걸음 중앙 {np.median(ov):.0f}) | 닫기 전 큐브 밀림 >3mm {np.mean(pu>3)*100:3.0f}%")
