#!/bin/zsh
# 사용: tools/edge_batch.sh <tag> <model_kit> [runner_dir]   (환경 변수 PY, BATCH_DIR, EDGE_MAX_DEG, RIGID 등을 전달)
TAG=$1; KIT=$2; RUN=${3:-}
[ -n "$TAG" ] && [ -n "$KIT" ] || { echo "usage: $0 <tag> <model_kit> [runner_dir]"; exit 1; }
HARNESS="${0:A:h}/fake_ros_sim.py"; PY=${PY:-python}
OUT=${BATCH_DIR:-/tmp/team14_batch}/$TAG; rm -rf $OUT; mkdir -p $OUT
cd "${0:A:h}/.."
poses=("-1.70 1.50 1.30" "-1.75 1.55 1.45" "-1.60 1.40 1.00")
i=0
for y in -0.060 -0.055 -0.050 -0.046; do for x in 0.270 0.300 0.330; do
  yaw=$(( (i % 3 - 1) * 0.5 )); p=${poses[$(( i % 3 + 1 ))]}
  echo "$i $x,$y,$yaw $p"; i=$((i+1))
done; done | xargs -P 10 -L 1 zsh -c 'OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 RIGID='"$RIGID"' YOLO_FAKE='"$YOLO_FAKE"' YOLO_TRACK='"$YOLO_TRACK"' YOLO_TRACK_SYNC='"${YOLO_TRACK_SYNC:-1}"' FAIL_HSV_S='"${FAIL_HSV_S:-0}"' EDGE_MAX_DEG='"${EDGE_MAX_DEG:-2.578}"' SUCCESS_SHRINK_MM='"$SUCCESS_SHRINK_MM"' NO_SUCCESS_STOP='"$NO_SUCCESS_STOP"' CUBE_PLACE=$1 RUNNER_DIR='"$RUN"' '"$PY"' '"$HARNESS"' '"$KIT"' $0 $2 $3 $4 30 > '"$OUT"'/case_$0.txt 2>&1'
ok=0
for f in $OUT/case_*.txt; do
  s=$(grep "^\[SIM\]" $f | sed -E 's/.*큐브 시작 \(([^)]*)\).*정책 끝 \(([^)]*)\) 목표안=([A-Za-z]*).*/start=(\1) end=(\2) goal=\3/')
  ed=$(grep -o "^\[EDGE\][^:]*" $f | head -1); e=$(grep -c "Traceback" $f); suc=$(grep -c "^\[SUCCESS\]" $f)
  echo "$(basename $f) | $s | success_msg $suc | err $e | $ed"
  grep "^\[SIM\]" $f | grep -q "정책 끝 ([^)]*) 목표안=True" && grep "^\[SIM\]" $f | grep -q "복귀 후 ([^)]*) 목표안=True" && ok=$((ok+1))
done
echo "[$TAG] 목표 안: $ok/12"
