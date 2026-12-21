"""ev17 묶음 요약. 사용: e17sum.py tag1 tag2 ..."""
import sys, json, ast, statistics as st, collections
for t in sys.argv[1:]:
    tot = 0; n = 0; parts = []; K = collections.Counter(); DX = []; DY = []; MG = []; HS = 0
    for s in "mocyn":
        try: R = [json.loads(l) for l in open(f"/tmp/pp_diag/map_e17{s}_{t}.jsonl")]
        except FileNotFoundError: parts.append(f"{s} -"); continue
        a = sum(r["A"] for r in R); tot += a; n += len(R); parts.append(f"{s} {a}/{len(R)}")
        K.update(r["kind"] for r in R if r["kind"] != "ok"); HS += sum(1 for r in R if r.get("hs_n"))
        for r in R:
            if r["stop"]:
                d = r["stop"] if isinstance(r["stop"], dict) else ast.literal_eval(r["stop"])
                DX.append(d["dx"]); DY.append(d["dy"]); MG.append(d["margin"])
    print(f"{t:8s} {tot}/{n} | {' '.join(parts)} | {dict(K)} | stop dx med {st.median(DX):+.1f} dy med {st.median(DY):+.1f} margin mean {st.mean(MG):.1f} | 보정 쓴 회차 {HS}")
