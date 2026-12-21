"""12-12 저녁: 하네스 로그의 성공 정지 시각(시작부터) 요약. 사용: harness_time.py <glob 접두어>... (예: /tmp/pp_diag/batch/fd_fold_dst8_0s2_)"""
import sys, glob, re, numpy as np
for pre in sys.argv[1:]:
    T = []; n = 0; ok = 0; hold = []
    for d in sorted(glob.glob(pre + "*")):
        for f in sorted(glob.glob(d + "/*.txt")):
            s = open(f, encoding="utf-8", errors="replace").read(); n += 1
            m = re.search(r"\[SUCCESS\].*시작부터 ([0-9.]+)s", s)
            if m: T.append(float(m.group(1)))
            h = re.search(r"\[HOLD\] 큐브를 쥐었습니다 \(턱 [0-9.]+ rad, t=([0-9.]+)s", s)
            if h: hold.append(float(h.group(1)))
            if re.search(r"정책 끝 \([^)]*\) 목표안=True", s) and re.search(r"복귀 후 \([^)]*\) 목표안=True", s): ok += 1
    T = np.array(T); H = np.array(hold)
    if len(T):
        print(f"{pre.split('/')[-1]}*: 성공 {ok}/{n}, 성공 정지 {len(T)}회 시작부터 중앙 {np.median(T):.1f} 90% {np.percentile(T,90):.1f} 최대 {T.max():.1f}s | 첫 쥐기 중앙 {np.median(H):.1f}s")
    else:
        print(f"{pre}: 성공 {ok}/{n}, 성공 정지 없음")
