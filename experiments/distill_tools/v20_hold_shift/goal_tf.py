"""12-11 저녁: 정책 관측(48)의 목표 관련 항목만 바꾸는 변환. env.py의 GOAL_OBS_SHIFT / GOAL_OBS_GAIN과 같은 계산.
 순서: d = 목표-큐브 (goal_rel_cube*0.2), 이동 d1 = d + s, 증폭 d2 = d1 + k*clip(d1,-c,c)
 바뀌는 항목: goal_rel_ee xy [36:38], goal_rel_cube [39:41], prox [41], margin [42]"""
import numpy as np
HW = 0.025


def parse(spec):
    """spec 예: "s=0.005,0;g=1,1,0.008" -> (s(2), k(2), c)"""
    s = np.zeros(2); k = np.zeros(2); c = 0.0; hk = np.zeros(2); hc = 0.0; global CUBE
    CUBE = None
    for part in [p for p in (spec or "").split(";") if p]:
        key, val = part.split("=")
        v = list(map(float, val.split(",")))
        if key == "s": s = np.array(v[:2])
        elif key == "g": k = np.array(v[:2]); c = v[2]
        elif key == "h": hk = np.array(v[:2]); hc = v[2]
        elif key == "c": CUBE = v  # sx,sy,x0,x1,y0,y1,j0,j1
    return s, k, c, hk, hc


XY_C = np.array([0.3175, 0.0]); XY_H = np.array([0.1075, 0.110]); QL5, QH5 = 0.02, 0.72


def cube_shift(X, v):
    """12-11 밤: 오른쪽 가장자리 집기용. 집게가 열려 있고 큐브가 그 구역에 있으면 큐브가 (sx,sy)만큼 옮겨진 것처럼 보이게 한다.
    가중치 = x 경사(x0->x1) * y 경사(y0->y1) * 턱 경사(j0->j1), 모두 0~1. 큐브 관련 항목 30:36, 39:43을 바꾼다."""
    sx, sy, x0, x1, y0, y1, j0, j1 = v
    cxy = X[:, 30:32] * XY_H + XY_C
    q5 = (X[:, 5] + 1.0) * 0.5 * (QH5 - QL5) + QL5
    w = np.clip((cxy[:, 0] - x0) / (x1 - x0), 0, 1) * np.clip((cxy[:, 1] - y0) / (y1 - y0), 0, 1) * np.clip((q5 - j0) / (j1 - j0), 0, 1)
    sh = w[:, None] * np.array([sx, sy])[None]
    X[:, 30:32] = np.clip((cxy + sh - XY_C) / XY_H, -5, 5)
    X[:, 32:34] = np.clip(X[:, 32:34] + sh / 0.15, -5, 5)
    X[:, 34:36] = np.clip(X[:, 34:36] + sh / 0.15, -5, 5)
    d = X[:, 39:41] * 0.20 - sh
    X[:, 39:41] = np.clip(d / 0.20, -5, 5)
    X[:, 41] = np.exp(-np.linalg.norm(d, axis=1) / HW)
    X[:, 42] = np.clip(np.min(HW - np.abs(d), axis=1) / HW, -2.0, 1.0)
    return X


def tf(X, spec):
    s, k, c, hk, hc = parse(spec)
    X = np.array(X, dtype=np.float64, copy=True)
    if CUBE is not None:
        X = cube_shift(X, CUBE)
        if not (spec.count("=") > 1): return X.astype(np.float32)
    d = X[:, 39:41] * 0.20
    d1 = d + s
    d2 = d1 + k * np.clip(d1, -c, c)
    d3 = d2 + hk * np.clip(d2, -hc, hc)  # h: 이동 목표 벡터만 증폭 (여유·근접도는 d2 기준)
    delta = d3 - d
    X[:, 36:38] = np.clip(X[:, 36:38] + delta / 0.20, -5, 5)
    X[:, 39:41] = np.clip(d3 / 0.20, -5, 5)
    X[:, 41] = np.exp(-np.linalg.norm(d2, axis=1) / HW)
    X[:, 42] = np.clip(np.min(HW - np.abs(d2), axis=1) / HW, -2.0, 1.0)
    return X.astype(np.float32)


PAN_XY = np.array([0.0388353, 0.0])


def radial_shift(X, hf, r):
    """12-20 fold10: 실행기 --hold-shift-mm와 같은 변환. 쥔 상태(hf=1)인 표본만 큐브 관측을 팬 축 -> 큐브 수평 방향으로 r(m)만큼 옮긴다.
    바뀌는 항목: 큐브 xy [30:32], 큐브-EE [32:34], 큐브-턱 중점 [34:36], 목표-큐브 [39:41], 근접도 [41], 여유 [42] (실행기 build_obs와 같은 계산)."""
    X = np.array(X, dtype=np.float64, copy=True)
    m = np.asarray(hf).astype(bool).reshape(-1)
    if r == 0.0 or not m.any():
        return X.astype(np.float32)
    cxy = X[:, 30:32] * XY_H + XY_C
    u = cxy - PAN_XY
    u = u / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-6)
    sh = float(r) * u * m[:, None]
    X[:, 30:32] = np.clip((cxy + sh - XY_C) / XY_H, -5, 5)
    X[:, 32:34] = np.clip(X[:, 32:34] + sh / 0.15, -5, 5)
    X[:, 34:36] = np.clip(X[:, 34:36] + sh / 0.15, -5, 5)
    d = X[:, 39:41] * 0.20 - sh
    X[:, 39:41] = np.clip(d / 0.20, -5, 5)
    X[:, 41] = np.where(m, np.exp(-np.linalg.norm(d, axis=1) / HW), X[:, 41])
    X[:, 42] = np.where(m, np.clip(np.min(HW - np.abs(d), axis=1) / HW, -2.0, 1.0), X[:, 42])
    return X.astype(np.float32)
