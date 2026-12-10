#!/bin/zsh
# 사용: tools/fold_batch.sh <tag> <model_kit> [runner_dir]   (환경 변수 PY, BATCH_DIR, RIGID, ROOT_CAM 등을 전달)
TAG=$1; KIT=$2; RUN=${3:-}
[ -n "$TAG" ] && [ -n "$KIT" ] || { echo "usage: $0 <tag> <model_kit> [runner_dir]"; exit 1; }
HARNESS="${0:A:h}/fake_ros_sim.py"; PY=${PY:-python}
OUT=${BATCH_DIR:-/tmp/team14_batch}/$TAG; rm -rf $OUT; mkdir -p $OUT
cd "${0:A:h}/.."
poses=("-1.70 1.50 1.30" "-1.75 1.55 1.45" "-1.60 1.40 1.00")
for sd in 0 1 2 3 4 5 6 7 8 9; do
  p=${poses[$(( sd % 3 + 1 ))]}
  echo "$sd $p"
done | xargs -P 10 -L 1 zsh -c 'OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 RIGID='"$RIGID"' ROOT_CAM='"$ROOT_CAM"' YOLO_FAKE='"$YOLO_FAKE"' YOLO_TRACK='"$YOLO_TRACK"' YOLO_TRACK_SYNC='"${YOLO_TRACK_SYNC:-1}"' FAIL_HSV_S='"${FAIL_HSV_S:-0}"' JITTER_S='"${JITTER_S:-0}"' NO_SUCCESS_STOP='"$NO_SUCCESS_STOP"' SUCCESS_SHRINK_MM='"$SUCCESS_SHRINK_MM"' NO_GRIP_CAP='"$NO_GRIP_CAP"' LOCAL_DBG='"$LOCAL_DBG"' ORACLE_HOLD='"$ORACLE_HOLD"' RUNNER_DIR='"$RUN"' '"$PY"' '"$HARNESS"' '"$KIT"' $0 $1 $2 $3 30 > '"$OUT"'/seed_$0.txt 2>&1'
ok=0
for sd in 0 1 2 3 4 5 6 7 8 9; do
  f=$OUT/seed_$sd.txt
  s=$(grep "^\[SIM\]" $f | sed -E 's/.*정책 끝 \(([^)]*)\) 목표안=([A-Za-z]*).*/end=(\1) goal=\2/')
  h=$(grep -c "^\[HOLD\] 큐브를 쥐었" $f); r=$(grep -c "^\[HOLD\] 해제 (턱이 끝까지" $f); o=$(grep -c "^\[HOLD\] 해제 (턱이 열림" $f)
  e=$(grep -c "Traceback" $f)
  c=$(grep "^\[SIM\]" $f | grep -o "중심만=[A-Za-z]*"); echo "seed $sd | $s $c | hold $h drop $r open $o | err $e"
  grep "^\[SIM\]" $f | grep -q "정책 끝 ([^)]*) 목표안=True" && grep "^\[SIM\]" $f | grep -q "복귀 후 ([^)]*) 목표안=True" && ok=$((ok+1))
done
echo "[$TAG] 정책 끝 목표 안: $ok/10"
