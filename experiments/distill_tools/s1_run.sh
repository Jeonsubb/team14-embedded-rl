#!/bin/zsh
# 12-12: 지도 s1(560) 한 번 + 요약 한 줄 -> /tmp/pp_diag/s1.txt. 사용: s1_run.sh <tag> <model> (EXPERT, EX_*, STOP_MODE 전달)
T=$1; M=$2; S0=${3:-70000}
zsh /tmp/pp_scripts/map_run.sh s1_$T ready $M 16 $S0 > /dev/null 2>&1
/Users/jeondonghun/embeded/.venv/bin/python - $T >> /tmp/pp_diag/s1.txt <<'EOF'
import json, sys, collections, numpy as np
T = sys.argv[1]; R = [json.loads(l) for l in open(f"/tmp/pp_diag/map_s1_{T}.jsonl")]
L = np.array([r["liftrec"]["true_gap"][0] for r in R if r.get("liftrec")])
print(f"{T} | {sum(r['A'] for r in R)}/{len(R)} {dict(collections.Counter(r['kind'] for r in R if not r['A']))} | 들 때 큐브-집게 x 중앙 {np.median(L):+.1f} sd {L.std():.1f} 8mm 넘음 {np.mean(L>8):.2f}")
EOF
