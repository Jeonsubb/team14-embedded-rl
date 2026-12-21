"""놓기 진단 요약: map_<tag>.jsonl의 rel(첫 열림 순간) 기록 -> 실제 오차, 관측 오차, 쥔 위치 치우침"""
import json, sys, numpy as np, collections
R = [json.loads(l) for t in sys.argv[1:] for l in open(f"/tmp/pp_diag/map_{t}.jsonl")]
print("회차", len(R), collections.Counter(r["kind"] for r in R))
rows = []
for r in R:
    if not r.get("rel"): continue
    e = r["rel"][0]
    rows.append((r["kind"], np.array(e["true"]), np.array(e["obs"]), np.array(e["gap"]), e["lift"], e["ez"], np.array(e["lead"]), e["yaw"], np.array(e["stale"]), len(r["rel"])))
print("첫 열림 기록", len(rows))
for k in ("ok", "place_out", "carry_or_place"):
    X = [x for x in rows if x[0] == k]
    if not X: continue
    T = np.array([x[1] for x in X]); O = np.array([x[2] for x in X]); G = np.array([x[3] for x in X]); S = np.array([x[8] for x in X])
    L = np.array([x[6] for x in X]); h = np.array([x[4] for x in X])
    oe = O - T
    print(f"[{k}] n {len(X)} | 실제 |d| 중앙 {np.median(np.linalg.norm(T,axis=1)):.1f} 90% {np.percentile(np.linalg.norm(T,axis=1),90):.1f} | 관측-실제 x {oe[:,0].mean():+.1f}±{oe[:,0].std():.1f} y {oe[:,1].mean():+.1f}±{oe[:,1].std():.1f} |오차|>6 {np.mean(np.linalg.norm(oe,axis=1)>6):.2f}"
          f" | 관측 |d| 중앙 {np.median(np.linalg.norm(O,axis=1)):.1f} 90% {np.percentile(np.linalg.norm(O,axis=1),90):.1f} | 큐브-집게 x {G[:,0].mean():+.1f}±{G[:,0].std():.1f} y {G[:,1].mean():+.1f}±{G[:,1].std():.1f} | 높이 중앙 {np.median(h):.1f} | lead xy 중앙 {np.median(np.linalg.norm(L[:,:2],axis=1)):.1f} | 낡음>3 {np.mean(np.linalg.norm(S,axis=1)>3):.2f} | 열림 횟수 평균 {np.mean([x[9] for x in X]):.2f}")
X = [x for x in rows if x[0] == "place_out"]
print("place_out 상세 (실제, 관측, 큐브-집게, 높이, lead, yaw, 낡음)")
for x in X[:40]:
    print("  ", x[1], x[2], x[3], x[4], x[6], x[7], x[8], x[9])
