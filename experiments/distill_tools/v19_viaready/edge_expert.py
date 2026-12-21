"""12-11 밤: 오른쪽 가장자리 집기 규칙 선생 (정책 관측 48개만 사용, 기억 없음).
켜지는 조건: 큐브(관측) x >= X0, y <= Y0, 그리고 (턱 > J_OPEN 또는 직전 행동이 닫기이고 턱 > J_DONE).
동작: 위치 명령 서보. 필요한 이동 e(큐브 - 열린 집게 중점)에서 명령이 이미 앞선 양(ee_err)을 빼서 행동을 낸다.
높이 목표는 정렬 오차에 따라 Z_HOVER~Z_G 사이에서 연속으로 정하고, 충분히 내려가고 맞으면 닫는다. pitch는 P_T로 유지."""
import os, numpy as np
XY_C = np.array([0.3175, 0.0]); XY_H = np.array([0.1075, 0.110]); QL5, QH5 = 0.02, 0.72
EE_LO = np.array([0.210, -0.110, 0.0095]); EE_HI = np.array([0.425, 0.110, 0.145])
P = dict(X0=0.305, Y0=-0.033, J_OPEN=0.35, J_DONE=0.20, Z_G=0.022, Z_HOVER=0.050, TOL=0.004, CLOSE_TOL=0.005, K=0.5, KZ=0.5, P_T=0.0, BX=0.0, BY=0.0)
for k in list(P):
    if os.environ.get("EX_" + k): P[k] = float(os.environ["EX_" + k])


def active(o):
    cxy = o[30:32] * XY_H + XY_C
    q5 = (o[5] + 1.0) * 0.5 * (QH5 - QL5) + QL5
    closing = o[47] < 0.0
    return bool(cxy[0] >= P["X0"] and cxy[1] <= P["Y0"] and (q5 > P["J_OPEN"] or (closing and q5 > P["J_DONE"])))


def act(o):
    e = o[34:36] * 0.15 + np.array([P["BX"], P["BY"]])   # 큐브 - 열린 집게 중점 (m), 치우침 보정 BX/BY
    lead = o[27:30] * 0.03                                 # 명령 EE - 실제 EE (m)
    z = (o[20] + 1.0) * 0.5 * (EE_HI[2] - EE_LO[2]) + EE_LO[2]
    pitch = float(np.arcsin(np.clip(-o[23], -1, 1)))
    q5 = (o[5] + 1.0) * 0.5 * (QH5 - QL5) + QL5
    en = float(np.linalg.norm(e))
    a = np.zeros(5)
    if o[47] < 0.0:                    # 이미 닫기 시작함: 자리 유지하고 끝까지 닫기
        a[:3] = np.clip(-lead / 0.006, -1, 1) * 0.5; a[4] = -1.0
    else:
        a[:2] = np.clip(P["K"] * (e - lead[:2]) / 0.006, -1, 1)
        f = float(np.clip((en - P["TOL"]) / (2.0 * P["TOL"]), 0.0, 1.0))
        zt = P["Z_G"] + f * (P["Z_HOVER"] - P["Z_G"])
        a[2] = np.clip(P["KZ"] * (zt - z - lead[2]) / 0.006, -1, 1)
        a[4] = -1.0 if (z <= P["Z_G"] + 0.004 and en <= P["CLOSE_TOL"]) else 1.0
    a[3] = np.clip((P["P_T"] - pitch) / 0.04, -1, 1) if P["P_T"] > 0 else 0.0
    return a.astype(np.float32)


R = dict(KR=0.3, NEAR=0.030, RBX=0.006, RBY=0.0, ZMAX=0.07, JR=0.35)  # 12-11 밤 집기 진단에서 고른 값
for k in list(R):
    if os.environ.get("EX_" + k): R[k] = float(os.environ["EX_" + k])


def resid_active(o):
    """잔차 보정: 구역 안, 턱 열림, 큐브와 열린 집게 중점이 NEAR 안, EE 높이 ZMAX 아래"""
    cxy = o[30:32] * XY_H + XY_C
    q5 = (o[5] + 1.0) * 0.5 * (QH5 - QL5) + QL5
    z = (o[20] + 1.0) * 0.5 * (EE_HI[2] - EE_LO[2]) + EE_LO[2]
    e = o[34:36] * 0.15
    return bool(cxy[0] >= P["X0"] and cxy[1] <= P["Y0"] and q5 > R["JR"] and float(np.linalg.norm(e)) < R["NEAR"] and z < R["ZMAX"])


def resid(o, a_pol):
    e = o[34:36] * 0.15 + np.array([R["RBX"], R["RBY"]])
    lead = o[27:30] * 0.03
    a = np.array(a_pol, dtype=np.float64).copy()
    a[:2] = np.clip(a[:2] + R["KR"] * (e - lead[:2]) / 0.006, -1, 1)
    return a.astype(np.float32)


def resid_batch(X, A):
    """X (N,48) 원래 관측, A (N,5) 선생 평균 행동(tanh) -> 잔차 보정한 행동, 적용 표본 마스크 (resid_active/resid와 같은 계산)"""
    X = np.asarray(X, dtype=np.float64); A = np.array(A, dtype=np.float64, copy=True)
    cxy = X[:, 30:32] * XY_H + XY_C
    q5 = (X[:, 5] + 1.0) * 0.5 * (QH5 - QL5) + QL5
    z = (X[:, 20] + 1.0) * 0.5 * (EE_HI[2] - EE_LO[2]) + EE_LO[2]
    e0 = X[:, 34:36] * 0.15
    m = (cxy[:, 0] >= P["X0"]) & (cxy[:, 1] <= P["Y0"]) & (q5 > R["JR"]) & (np.linalg.norm(e0, axis=1) < R["NEAR"]) & (z < R["ZMAX"])
    e = e0 + np.array([R["RBX"], R["RBY"]])
    lead = X[:, 27:29] * 0.03
    A[m, :2] = np.clip(A[m, :2] + R["KR"] * (e[m] - lead[m]) / 0.006, -1, 1)
    return A, m


V = dict(ZHI=0.072, ZH=0.055, PR=0.70, KP=0.3)  # 12-11 밤 e3a 값
for k in list(V):
    if os.environ.get("EX_" + k): V[k] = float(os.environ["EX_" + k])


def recov_active(o):
    """회복: 구역 안, 턱 열림, EE가 ZHI보다 높음 (헛손질 뒤 높이 상한·손목 한계에 걸려 멈춘 자세)"""
    cxy = o[30:32] * XY_H + XY_C
    q5 = (o[5] + 1.0) * 0.5 * (QH5 - QL5) + QL5
    z = (o[20] + 1.0) * 0.5 * (EE_HI[2] - EE_LO[2]) + EE_LO[2]
    return bool(cxy[0] >= P["X0"] and cxy[1] <= P["Y0"] and q5 > P["J_OPEN"] and z > V["ZHI"])


def recov(o):
    e = o[34:36] * 0.15
    lead = o[27:30] * 0.03
    z = (o[20] + 1.0) * 0.5 * (EE_HI[2] - EE_LO[2]) + EE_LO[2]
    pitch = float(np.arcsin(np.clip(-o[23], -1, 1)))
    a = np.zeros(5)
    a[:2] = np.clip(0.5 * (e - lead[:2]) / 0.006, -1, 1)
    a[2] = np.clip(0.5 * (V["ZH"] - z - lead[2]) / 0.006, -1, 1)
    a[3] = np.clip(V["KP"] * (V["PR"] - pitch) / 0.04, -1, 1)
    a[4] = 1.0
    return a.astype(np.float32)


def apply(o, a_pol, mode):
    """mode "2": 잔차만, "3": 잔차 + 회복, "4": 3 + 놓기 규칙. 반환 (행동, 적용 여부)"""
    if mode == "4": return apply4(o, a_pol)
    if mode == "5": return apply5(o, a_pol)
    if mode == "8":
        A2, m = (apply_batch8b if os.environ.get("EX_H8V", "2") == "2" else apply_batch8)(np.asarray(o, dtype=np.float64)[None], np.asarray(a_pol, dtype=np.float64)[None])
        return A2[0].astype(np.float32), bool(m[0])
    if mode == "7":
        A2, m = apply_batch7(np.asarray(o, dtype=np.float64)[None], np.asarray(a_pol, dtype=np.float64)[None])
        return A2[0].astype(np.float32), bool(m[0])
    if mode == "6":  # 12-12: 문턱만 (이미 3을 배운 학생 위에 얹을 때)
        o2 = np.asarray(o, dtype=np.float64)[None]
        if gate5_mask(o2)[0]: return gate5(o2, np.asarray(a_pol, dtype=np.float64)[None])[0].astype(np.float32), True
        return a_pol, False
    if mode in ("3",) and recov_active(o): return recov(o), True
    if mode in ("2", "3") and resid_active(o): return resid(o, a_pol), True
    return a_pol, False


def apply_batch(X, A, mode):
    """apply()의 묶음판. X (N,48) 원래 관측, A (N,5) 선생 평균 행동 -> (행동, 바뀐 표본 마스크)"""
    A2, m = resid_batch(X, A)
    if mode == "3":
        X = np.asarray(X, dtype=np.float64)
        cxy = X[:, 30:32] * XY_H + XY_C
        q5 = (X[:, 5] + 1.0) * 0.5 * (QH5 - QL5) + QL5
        z = (X[:, 20] + 1.0) * 0.5 * (EE_HI[2] - EE_LO[2]) + EE_LO[2]
        mv = (cxy[:, 0] >= P["X0"]) & (cxy[:, 1] <= P["Y0"]) & (q5 > P["J_OPEN"]) & (z > V["ZHI"])
        if mv.any():
            e = X[mv, 34:36] * 0.15; lead = X[mv, 27:30] * 0.03
            pitch = np.arcsin(np.clip(-X[mv, 23], -1, 1))
            B = np.zeros((int(mv.sum()), 5))
            B[:, :2] = np.clip(0.5 * (e - lead[:, :2]) / 0.006, -1, 1)
            B[:, 2] = np.clip(0.5 * (V["ZH"] - z[mv] - lead[:, 2]) / 0.006, -1, 1)
            B[:, 3] = np.clip(V["KP"] * (V["PR"] - pitch) / 0.04, -1, 1)
            B[:, 4] = 1.0
            A2[mv] = B; m = m | mv
    return A2, m


# 12-11 밤 (mode 4): 놓기 규칙. 쥔 큐브가 목표 PL_NEAR 안이면 x·y를 목표 중심(+조준) 쪽으로 당기고,
# 지각 오차가 축별 PL_TOL보다 크면 놓지 않고(턱 닫기 유지) EE를 PL_ZUP까지 살짝 들어 맞춘다.
# 팔이 따라오지 못하면(명령이 앞선 양 > PL_LEADMAX) 놓기를 막지 않는다 (도달 한계에서 영원히 맴도는 것 방지).
PL = dict(PL_KP=0.3, PL_TOL=0.005, PL_NEAR=0.040, PL_AIMX=0.002, PL_AIMY=0.0, PL_LEADMAX=0.012, PL_ZUP=0.024, PL_JHOLD=0.30, PL_GAP=0.030)
for k in list(PL):
    if os.environ.get("EX_" + k): PL[k] = float(os.environ["EX_" + k])


def place_active(o):
    q5 = (o[5] + 1.0) * 0.5 * (QH5 - QL5) + QL5
    gap = o[34:36] * 0.15; d = o[39:41] * 0.20
    return bool(q5 < PL["PL_JHOLD"] and float(np.linalg.norm(gap)) < PL["PL_GAP"] and float(np.linalg.norm(d)) < PL["PL_NEAR"])


def place(o, a_pol):
    d = o[39:41] * 0.20; e = d - np.array([PL["PL_AIMX"], PL["PL_AIMY"]])
    lead = o[27:30] * 0.03
    z = (o[20] + 1.0) * 0.5 * (EE_HI[2] - EE_LO[2]) + EE_LO[2]
    a = np.array(a_pol, dtype=np.float64).copy()
    a[:2] = np.clip(a[:2] + PL["PL_KP"] * (e - lead[:2]) / 0.006, -1, 1)
    if float(np.max(np.abs(e))) > PL["PL_TOL"] and float(np.linalg.norm(lead[:2])) < PL["PL_LEADMAX"]:
        a[4] = min(a[4], -1.0)
        a[2] = max(a[2], float(np.clip(0.5 * (PL["PL_ZUP"] - z - lead[2]) / 0.006, -1, 1)))
    return a.astype(np.float32)


def apply4(o, a_pol):
    if recov_active(o): return recov(o), True
    if resid_active(o): return resid(o, a_pol), True
    if place_active(o): return place(o, a_pol), True
    return a_pol, False


def apply_batch4(X, A):
    X = np.asarray(X, dtype=np.float64)
    A2, m = apply_batch(X, A, "3")
    q5 = (X[:, 5] + 1.0) * 0.5 * (QH5 - QL5) + QL5
    gap = X[:, 34:36] * 0.15; d = X[:, 39:41] * 0.20
    mp = (~m) & (q5 < PL["PL_JHOLD"]) & (np.linalg.norm(gap, axis=1) < PL["PL_GAP"]) & (np.linalg.norm(d, axis=1) < PL["PL_NEAR"])
    if mp.any():
        e = d[mp] - np.array([PL["PL_AIMX"], PL["PL_AIMY"]]); lead = X[mp, 27:30] * 0.03
        z = (X[mp, 20] + 1.0) * 0.5 * (EE_HI[2] - EE_LO[2]) + EE_LO[2]
        B = A2[mp].copy()
        B[:, :2] = np.clip(B[:, :2] + PL["PL_KP"] * (e - lead[:, :2]) / 0.006, -1, 1)
        hold = (np.max(np.abs(e), axis=1) > PL["PL_TOL"]) & (np.linalg.norm(lead[:, :2], axis=1) < PL["PL_LEADMAX"])
        B[hold, 4] = np.minimum(B[hold, 4], -1.0)
        B[hold, 2] = np.maximum(B[hold, 2], np.clip(0.5 * (PL["PL_ZUP"] - z[hold] - lead[hold, 2]) / 0.006, -1, 1))
        A2[mp] = B; m = m | mp
    return A2, m


# 12-12 새벽 (mode 5): 느슨한 놓기 문턱. 진단(rd15): 넘침 실패는 관측 오차 ±3 mm인데도 정책이 |d| 15 mm에서 놓는다.
# 쥔 큐브가 목표 G5_NEAR 안이고 관측 |d|축최대 > G5_TOL이면 턱을 닫아 두고 x·y를 목표 쪽으로 당기며 살짝 든다(위쪽 하한 G5_UP).
# 오차가 문턱 안이면 정책 그대로 (모드 4의 5 mm 문턱·24 mm 들기는 맴돌기를 만들었음).
G5 = dict(G5_TOL=0.011, G5_NEAR=0.045, G5_KP=0.4, G5_UP=0.3, G5_JHOLD=0.30, G5_GAP=0.030)
for k in list(G5):
    if os.environ.get("EX_" + k): G5[k] = float(os.environ["EX_" + k])


def gate5_mask(X):
    X = np.asarray(X, dtype=np.float64)
    q5 = (X[:, 5] + 1.0) * 0.5 * (QH5 - QL5) + QL5
    gap = X[:, 34:36] * 0.15; d = X[:, 39:41] * 0.20
    return (q5 < G5["G5_JHOLD"]) & (np.linalg.norm(gap, axis=1) < G5["G5_GAP"]) & (np.linalg.norm(d, axis=1) < G5["G5_NEAR"]) & (np.max(np.abs(d), axis=1) > G5["G5_TOL"])


def gate5(X, A):
    X = np.asarray(X, dtype=np.float64); B = np.array(A, dtype=np.float64).copy()
    d = X[:, 39:41] * 0.20; lead = X[:, 27:30] * 0.03
    B[:, :2] = np.clip(B[:, :2] + G5["G5_KP"] * (d - lead[:, :2]) / 0.006, -1, 1)
    B[:, 2] = np.maximum(B[:, 2], G5["G5_UP"])
    B[:, 4] = -1.0
    return B


def apply_batch5(X, A):
    A2, m = apply_batch(X, A, "3")
    mg = (~m) & gate5_mask(X)
    if mg.any():
        A2[mg] = gate5(np.asarray(X)[mg], A2[mg]); m = m | mg
    return A2, m


def apply5(o, a_pol):
    A2, m = apply_batch5(np.asarray(o, dtype=np.float64)[None], np.asarray(a_pol, dtype=np.float64)[None])
    return A2[0].astype(np.float32), bool(m[0])


def apply_batch6(X, A):
    A2 = np.array(A, dtype=np.float64).copy(); m = gate5_mask(X)
    if m.any(): A2[m] = gate5(np.asarray(X)[m], A2[m])
    return A2, m


# 12-12 새벽 (mode 7): 학생(dst7_3) 위에 얹는 조합 선생.
#  회복(구역 X0, z > ZHI) + 내려가기(구역, 턱 열림, 큐브와 열린 집게 중점이 DS_E 안인데 z > DS_ON이면 DS_ZT까지 내림, pitch는 PR 쪽)
#  + (E7_RES=1이면 잔차) + (E7_GATE=1이면 놓기 문턱). 진단: (330,-60)에서 큐브 바로 위 65~80 mm에 떠서 내려가지 않음.
D7 = dict(DS_E=0.010, DS_ON=0.045, DS_ZT=0.032, DS_KP=0.3, E7_RES=0.0, E7_GATE=0.0, E7_REC=1.0, E7_DS=1.0,
          G2_GAP=0.022, G2_Z=0.045, G2_TOL=0.011, G2_NEAR=0.026, G2_KP=0.4, G2_UP=0.15,
          RG_NEAR=0.030, RG_BX=0.0, RG_BY=0.0, RG_K=0.3,
          E7_GH=0.0, GH_Q=0.15, GH_E=0.030, GH_Z=0.070,
          E7_REL=0.0, REL_Q=0.30, REL_Z=0.030, REL_E=0.007, REL_GAP=0.015, REL_HOLD=1.0, REL_LEAD=0.0, REL_QD=0.0)
for k in list(D7):
    if os.environ.get("EX_" + k): D7[k] = float(os.environ["EX_" + k])


def apply_batch7(X, A):
    X = np.asarray(X, dtype=np.float64); A2 = np.array(A, dtype=np.float64).copy()
    cxy = X[:, 30:32] * XY_H + XY_C
    q5 = (X[:, 5] + 1.0) * 0.5 * (QH5 - QL5) + QL5
    z = (X[:, 20] + 1.0) * 0.5 * (EE_HI[2] - EE_LO[2]) + EE_LO[2]
    e = X[:, 34:36] * 0.15; lead = X[:, 27:30] * 0.03
    pitch = np.arcsin(np.clip(-X[:, 23], -1, 1))
    reg = (cxy[:, 0] >= P["X0"]) & (cxy[:, 1] <= P["Y0"]) & (q5 > P["J_OPEN"])
    m = np.zeros(len(X), dtype=bool)
    if D7["E7_RES"] == 1:
        A2, mr = resid_batch(X, A2); m |= mr
    elif D7["E7_RES"] == 2:
        # 12-12: 집기 중앙 맞추기를 오른쪽 가장자리 밖 전체로 (가장자리는 dst7_3이 이미 배움). 진단: 들 때 큐브-집게 x 8~16 mm면 실패율 15%
        edge = (cxy[:, 0] >= 0.305) & (cxy[:, 1] <= -0.033)
        mr = (~edge) & (q5 > R["JR"]) & (np.linalg.norm(e, axis=1) < D7["RG_NEAR"]) & (z < R["ZMAX"])
        if mr.any():
            eg = e[mr] + np.array([D7["RG_BX"], D7["RG_BY"]])
            A2[mr, :2] = np.clip(A2[mr, :2] + D7["RG_K"] * (eg - lead[mr, :2]) / 0.006, -1, 1)
            m |= mr
    mv = reg & (z > V["ZHI"]) if D7["E7_REC"] > 0 else np.zeros(len(X), dtype=bool)
    if mv.any():
        B = np.zeros((int(mv.sum()), 5))
        B[:, :2] = np.clip(0.5 * (e[mv] - lead[mv, :2]) / 0.006, -1, 1)
        B[:, 2] = np.clip(0.5 * (V["ZH"] - z[mv] - lead[mv, 2]) / 0.006, -1, 1)
        B[:, 3] = np.clip(V["KP"] * (V["PR"] - pitch[mv]) / 0.04, -1, 1)
        B[:, 4] = 1.0
        A2[mv] = B; m |= mv
    md = reg & (~mv) & (np.linalg.norm(e, axis=1) < D7["DS_E"]) & (z > D7["DS_ON"]) if D7["E7_DS"] > 0 else np.zeros(len(X), dtype=bool)
    if md.any():
        A2[md, 2] = np.minimum(A2[md, 2], np.clip(0.5 * (D7["DS_ZT"] - z[md] - lead[md, 2]) / 0.006, -1, 1))
        A2[md, 3] = np.clip(D7["DS_KP"] * (V["PR"] - pitch[md]) / 0.04, -1, 1)
        m |= md
    if D7["E7_GH"] > 0:
        # 12-12: 닫는 동안 제자리 (진단: 닫는 1.6초 동안 큐브를 40 mm 끌고 가서 손끝에 얕게 물리고, 나르다 미끄러져 떨어짐)
        # 직전 턱 행동이 닫기(o[47] < 0)이고 턱이 아직 GH_Q보다 열려 있고 큐브가 집게 가까이(GH_E)·낮게(z < GH_Z) 있으면 x·y·z 명령을 실제 위치에 묶고 끝까지 닫는다.
        mh = (~m) & (X[:, 47] < 0) & (q5 > D7["GH_Q"]) & (q5 < 0.45) & (np.linalg.norm(e, axis=1) < D7["GH_E"]) & (z < D7["GH_Z"])
        if mh.any():
            A2[mh, :3] = np.clip(-0.5 * lead[mh] / 0.006, -1, 1)
            A2[mh, 3] = 0.0
            A2[mh, 4] = -1.0
            m |= mh
    if D7["E7_REL"] > 0:
        # 12-12 저녁: 쥔 큐브를 목표 안에 내려놓고도 턱을 안 열고 다시 들어 옮기기를 반복하는 맴돌기 (격자 실패 28회 중 9회가 실제 |d| <= 8 mm로 1초 넘게 쥔 채)
        # 쥐고 있고(턱 < REL_Q) 큐브가 집게 안(|큐브-집게 중점| < REL_GAP)이며 낮고(EE z < REL_Z) 관측 큐브-목표가 축마다 REL_E 안이면 턱을 연다 (REL_HOLD면 x·y·z는 제자리)
        dq = X[:, 39:41] * 0.20
        mrl = (~m) & (q5 < D7["REL_Q"]) & (np.linalg.norm(e, axis=1) < D7["REL_GAP"]) & (z < D7["REL_Z"]) & (np.max(np.abs(dq), axis=1) < D7["REL_E"])
        # 12-12 밤: 공식 조건(잡음 없음)에서는 큐브를 목표 쪽으로 옮기는 도중 창에 들어오자마자 놓아 미끄러짐 (257 -> 232/260).
        # REL_LEAD > 0이면 명령이 앞선 양(x·y)이 그보다 작을 때, REL_QD > 0이면 팔 관절 속도(정규화) 최대가 그보다 작을 때만 (멈춰 있을 때만 놓기)
        if D7["REL_LEAD"] > 0: mrl &= np.linalg.norm(lead[:, :2], axis=1) < D7["REL_LEAD"]
        if D7["REL_QD"] > 0: mrl &= np.max(np.abs(X[:, 6:10]), axis=1) < D7["REL_QD"]
        if mrl.any():
            if D7["REL_HOLD"] > 0:
                A2[mrl, :3] = np.clip(-0.5 * lead[mrl] / 0.006, -1, 1)
                A2[mrl, 3] = 0.0
            A2[mrl, 4] = 1.0
            m |= mrl
    if D7["E7_GATE"] == 1:
        mg = (~m) & gate5_mask(X)
        if mg.any(): A2[mg] = gate5(X[mg], A2[mg]); m |= mg
    elif D7["E7_GATE"] == 2:
        # 12-12: 좁은 문턱. 정책이 열려고 할 때(평균 턱 행동 > 0)만, 잘 쥐었고(|큐브-집게| < G2_GAP) 낮게 내려온(z < G2_Z) 상태에서
        # 관측 오차가 G2_TOL < |d|축최대 이고 |d| < G2_NEAR이면 닫아 두고 x·y를 당기며 살짝 든다. 먼 곳에서 다시 쥐려고 여는 것은 그대로 둔다.
        q5 = (X[:, 5] + 1.0) * 0.5 * (QH5 - QL5) + QL5
        d = X[:, 39:41] * 0.20
        dinf = np.max(np.abs(d), axis=1)
        mg = (~m) & (A2[:, 4] > 0) & (q5 < G5["G5_JHOLD"]) & (np.linalg.norm(e, axis=1) < D7["G2_GAP"]) & (z < D7["G2_Z"]) \
            & (dinf > D7["G2_TOL"]) & (np.linalg.norm(d, axis=1) < D7["G2_NEAR"])
        if mg.any():
            B = A2[mg].copy()
            B[:, :2] = np.clip(B[:, :2] + D7["G2_KP"] * (d[mg] - lead[mg, :2]) / 0.006, -1, 1)
            B[:, 2] = np.maximum(B[:, 2], D7["G2_UP"])
            B[:, 4] = -1.0
            A2[mg] = B; m |= mg
    return A2, m


# 12-19 (mode 8): 높이에서 먼저 맞추기 선생 (dst8_0 위에 얹음). 실물·시뮬 모두 오른쪽 큐브에서 열린 집게 중점이 큐브보다 옆으로
# 약 22~25 mm 벗어난 채 45 mm 아래로 내려온 뒤 초당 50~110 mm로 옆으로 쓸었다 (실물은 처짐 10 mm 남짓 때문에 턱이 큐브를 침).
# 턱이 열려 있고 큐브가 집게 가까이(HI_NEAR) 있으며 목표에서 멀 때(HI_GOAL), 어긋남 |e|가 HI_E0~HI_E1 사이면 높이 하한을
# 0~HI_Z로 연속으로 올린다. 하한보다 HI_SLACK 넘게 낮으면 x·y는 제자리에 두고 먼저 올리고, 그렇지 않으면 x·y를 큐브 쪽으로 맞춘다.
H8 = dict(HI_E0=0.012, HI_E1=0.020, HI_Z=0.055, HI_NEAR=0.050, HI_GOAL=0.050, HI_JO=0.45, HI_K=0.3, HI_KZ=0.5, HI_SLACK=0.008, HI_BAND=0.010)
for k in list(H8):
    if os.environ.get("EX_" + k): H8[k] = float(os.environ["EX_" + k])


def apply_batch8(X, A):
    X = np.asarray(X, dtype=np.float64); A2 = np.array(A, dtype=np.float64).copy()
    q5 = (X[:, 5] + 1.0) * 0.5 * (QH5 - QL5) + QL5
    z = (X[:, 20] + 1.0) * 0.5 * (EE_HI[2] - EE_LO[2]) + EE_LO[2]
    e = X[:, 34:36] * 0.15; lead = X[:, 27:30] * 0.03; d = X[:, 39:41] * 0.20
    en = np.linalg.norm(e, axis=1)
    f = np.clip((en - H8["HI_E0"]) / (H8["HI_E1"] - H8["HI_E0"]), 0.0, 1.0)
    zf = f * H8["HI_Z"]
    m = (q5 > H8["HI_JO"]) & (en < H8["HI_NEAR"]) & (np.linalg.norm(d, axis=1) > H8["HI_GOAL"]) & (f > 0.0) & (z < zf + H8["HI_BAND"])
    if m.any():
        up = np.clip(H8["HI_KZ"] * (zf[m] - z[m] - lead[m, 2]) / 0.006, -1, 1)
        A2[m, 2] = np.maximum(A2[m, 2], up)
        low = z[m] < zf[m] - H8["HI_SLACK"]
        B = A2[m]
        B[low, :2] = np.clip(-0.5 * lead[m][low, :2] / 0.006, -1, 1)
        B[~low, :2] = np.clip(B[~low, :2] + H8["HI_K"] * (e[m][~low] - lead[m][~low, :2]) / 0.006, -1, 1)
        B[f[m] >= 0.5, 4] = 1.0
        A2[m] = B
    return A2, m


# 12-19 (mode 8 v2): 패드 기준. 첫 판(|e| 50 mm 안이면 하한·낮으면 x·y 묶기)은 옆에서 낮게 다가오는 정책과 |e| 50 mm 근처에서
# 오르내리기를 반복해 시뮬 지도 130 -> 111/140. 이번 판은 열린 턱 패드(고정·움직이는 턱, 닫는 축 ee_cls를 따라 중점에서 w/2)가
# 큐브 중심에서 H2_RP 안으로 낮게(z < H2_Z) 올 때만 위험으로 보고 올린다(많이 낮으면 x·y를 묶고 먼저 올림). 그리고 |e|가 H2_E0~H2_E1이면
# (패드가 큐브에 걸칠 만큼 어긋남) 높이 하한을 0~H2_Z로 연속으로 둔다 (|e| > H2_E2는 하한 없음 = 멀리서 낮게 다가오는 것은 그대로).
H2 = dict(H2_RP=0.024, H2_Z=0.055, H2_E0=0.014, H2_E1=0.022, H2_E2=0.032, H2_GOAL=0.050, H2_JO=0.45, H2_K=0.3, H2_KZ=0.5, H2_SLACK=0.010, H2_BAND=0.010)
for k in list(H2):
    if os.environ.get("EX_" + k): H2[k] = float(os.environ["EX_" + k])


def apply_batch8b(X, A):
    X = np.asarray(X, dtype=np.float64); A2 = np.array(A, dtype=np.float64).copy()
    q5 = (X[:, 5] + 1.0) * 0.5 * (QH5 - QL5) + QL5
    z = (X[:, 20] + 1.0) * 0.5 * (EE_HI[2] - EE_LO[2]) + EE_LO[2]
    e = X[:, 34:36] * 0.15; lead = X[:, 27:30] * 0.03; d = X[:, 39:41] * 0.20
    cls = X[:, 24:26]; cls = cls / np.maximum(np.linalg.norm(cls, axis=1, keepdims=True), 1e-6)
    w = 0.0542 + (q5 - 0.45) * (0.0688 - 0.0542) / 0.23
    dp = np.minimum(np.linalg.norm(e + 0.5 * w[:, None] * cls, axis=1), np.linalg.norm(e - 0.5 * w[:, None] * cls, axis=1))
    en = np.linalg.norm(e, axis=1)
    ok = (q5 > H2["H2_JO"]) & (np.linalg.norm(d, axis=1) > H2["H2_GOAL"])
    danger = ok & (dp < H2["H2_RP"]) & (z < H2["H2_Z"])
    fa = np.clip((en - H2["H2_E0"]) / (H2["H2_E1"] - H2["H2_E0"]), 0.0, 1.0) * (en <= H2["H2_E2"])
    zf = np.maximum(np.where(danger, H2["H2_Z"], 0.0), fa * H2["H2_Z"])
    m = ok & (zf > 0.0) & (z < zf + H2["H2_BAND"])
    if m.any():
        up = np.clip(H2["H2_KZ"] * (zf[m] - z[m] - lead[m, 2]) / 0.006, -1, 1)
        B = A2[m]
        B[:, 2] = np.maximum(B[:, 2], up)
        low = danger[m] & (z[m] < zf[m] - H2["H2_SLACK"])
        B[low, :2] = np.clip(-0.5 * lead[m][low, :2] / 0.006, -1, 1)
        B[~low, :2] = np.clip(B[~low, :2] + H2["H2_K"] * (e[m][~low] - lead[m][~low, :2]) / 0.006, -1, 1)
        B[en[m] > 0.016, 4] = 1.0
        A2[m] = B
    return A2, m
