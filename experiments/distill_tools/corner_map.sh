#!/bin/zsh
# 12-12: 구석 8곳 빠른 지도 (DR). 사용: corner_map.sh <tag> <model> [n_per_pt] [seed0]  (EXPERT, EX_* 전달)
T=$1; M=$2; N=${3:-24}; S0=${4:-130000}
MAP_PTS="0.330,-0.060;0.330,-0.045;0.315,-0.060;0.270,-0.060;0.285,-0.060;0.330,0.060;0.270,0.060;0.330,0.045" zsh /tmp/pp_scripts/map_run.sh cm_$T ready $M $N $S0 > /dev/null 2>&1
/Users/jeondonghun/embeded/.venv/bin/python - $T >> /tmp/pp_diag/cm.txt <<'EOF'
import json, sys, collections
T = sys.argv[1]; R = [json.loads(l) for l in open(f"/tmp/pp_diag/map_cm_{T}.jsonl")]
by = collections.defaultdict(list)
for r in R: by[tuple(r["pt"])].append(r)
s = " ".join(f"({int(p[0]*1000)},{int(p[1]*1000)}){sum(x['A'] for x in v)}" for p, v in by.items())
print(f"{T} | {sum(r['A'] for r in R)}/{len(R)} {dict(collections.Counter(r['kind'] for r in R if not r['A']))} | {s}")
EOF
