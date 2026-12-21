"""map_*.jsonl 요약: 자리별 성공 표 + 실패 유형 + 놓은 위치 통계. 사용: map_sum.py file.jsonl [file2 ...]"""
import sys, json, numpy as np, collections
for fn in sys.argv[1:]:
    R = [json.loads(l) for l in open(fn)]
    print(f"== {fn}  A {sum(r['A'] for r in R)}/{len(R)}")
    by = collections.defaultdict(list)
    for r in R: by[tuple(r["pt"]) if r["pt"] else None].append(r)
    xs = sorted({k[0] for k in by if k}); ys = sorted({k[1] for k in by if k})
    if xs:
        print("   x\\y " + " ".join(f"{y*1000:6.0f}" for y in ys))
        for x in xs:
            row = []
            for y in ys:
                L = by.get((x, y), [])
                row.append(f"{sum(r['A'] for r in L):3d}/{len(L):<2d}" if L else "   -  ")
            print(f"  {x*1000:4.0f} " + " ".join(row))
    kinds = collections.Counter(r["kind"] for r in R)
    print("  실패 유형:", {k: v for k, v in kinds.items() if k != "ok"})
    S = [r["stop"] for r in R if r["stop"]]
    if S:
        dx = np.array([s["dx"] for s in S]); dy = np.array([s["dy"] for s in S]); yw = np.array([s["yaw"] for s in S]); mg = np.array([s["margin"] for s in S])
        print(f"  정지 {len(S)}회: dx 평균 {dx.mean():+.1f} sd {dx.std():.1f} | dy 평균 {dy.mean():+.1f} sd {dy.std():.1f} | |yaw| 평균 {np.abs(yw).mean():.1f}° | 여유 중앙 {np.median(mg):.1f} mm, 여유<2mm {np.sum(mg<2)}회, <0 {np.sum(mg<0)}회")
        ts = [r["t_stop"] for r in R if r["A"]]
        print(f"  성공 정지 시각 중앙 {np.median(ts):.1f}s, 90% {np.percentile(ts,90):.1f}s, 최대 {max(ts):.1f}s")
