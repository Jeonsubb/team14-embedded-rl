import sys, json, numpy as np
R = [json.loads(l) for l in open(sys.argv[1])]
ev = [(r, e) for r in R for e in r["events"]]
def st(sel, name):
    if not sel: print(name, "없음"); return
    d = np.array([e["d"] for _, e in sel]); a = np.array([e["ang"] for _, e in sel]); jm = np.array([e["jaw_min"] for _, e in sel])
    print(f"{name:10s} n={len(sel):3d}  dx {d[:,0].mean():+5.1f}±{d[:,0].std():4.1f}  dy {d[:,1].mean():+5.1f}±{d[:,1].std():4.1f}  dz {d[:,2].mean():+5.1f}±{d[:,2].std():4.1f}  |ang| {np.abs(a).mean():4.1f}  jaw_min {jm.mean():.2f}")
st([x for x in ev if x[1]["res"]], "성공")
st([x for x in ev if not x[1]["res"]], "실패")
# 첫 닫힘만
first = [(r, r["events"][0]) for r in R if r["events"]]
st([x for x in first if x[1]["res"]], "첫닫힘성공")
st([x for x in first if not x[1]["res"]], "첫닫힘실패")
print("못 든 회차:", sum(not r["lifted"] for r in R), "/", len(R))
# 위치별
from collections import defaultdict
g = defaultdict(list)
for r in R:
    key = tuple(r["pt"]) if r["pt"] else (round(r["cube0"][0] / 10) * 10, round(r["cube0"][1] / 10) * 10)
    g[key].append(r)
for k in sorted(g):
    rs = g[k]; fe = [e for r in rs for e in r["events"] if not e["res"]]
    s = f"{k}: 들어 올림 {sum(r['lifted'] for r in rs)}/{len(rs)}, 실패 닫힘 {len(fe)}"
    if fe:
        d = np.array([e["d"] for e in fe]); s += f"  실패 d=({d[:,0].mean():+.1f},{d[:,1].mean():+.1f},{d[:,2].mean():+.1f})"
    se = [e for r in rs for e in r["events"] if e["res"]]
    if se:
        d = np.array([e["d"] for e in se]); s += f"  성공 d=({d[:,0].mean():+.1f},{d[:,1].mean():+.1f})"
    print(s)
if len(sys.argv) > 2:
    for r, e in ev:
        if not e["res"]: print(r["seed"], [round(v) for v in r["cube0"]], [round(v, 1) for v in e["d"]], round(e["ang"], 1), round(e["jaw_min"], 2), round(e["t"], 1))
