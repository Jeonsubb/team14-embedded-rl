"""12-12 저녁: 접근 구간 시간 요약. 사용: appr_sum.py a.jsonl [b.jsonl ...]"""
import sys, json, numpy as np
def q(a, p): a = [x for x in a if x is not None]; return np.percentile(a, p) if a else float("nan")
for fn in sys.argv[1:]:
    R = [json.loads(l) for l in open(fn)]
    ok = [r for r in R if r["A"]]
    kinds = {}
    for r in R: kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
    ap = [r.get("appr", {}) for r in R]
    zm = [a.get("zmax") for a in ap]; tx = [a.get("t_x24") for a in ap]; tab = [a.get("t_above") for a in ap]; tc = [a.get("t_close") for a in ap]
    tl = [r["t_lift"] for r in R]; ts = [r["t_stop"] for r in ok]
    print(f"{fn.split('/')[-1]}: A {len(ok)}/{len(R)} {kinds}")
    print(f"  zmax med {q(zm,50):.0f} p90 {q(zm,90):.0f} | t_x24 med {q(tx,50):.1f} | t_above med {q(tab,50):.1f} p90 {q(tab,90):.1f} | t_close med {q(tc,50):.1f} p90 {q(tc,90):.1f}"
          f" | t_lift med {q(tl,50):.1f} p90 {q(tl,90):.1f} | t_stop med {q(ts,50):.1f} p90 {q(ts,90):.1f} p95 {q(ts,95):.1f} max {q(ts,100):.1f}")
