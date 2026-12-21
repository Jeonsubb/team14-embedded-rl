#!/bin/zsh
# 사용: MODEL=hs_b zsh apply_kit.sh  -> 두 fold9 키트에 학생 가중치 적용, 실행기 놓기 보정 상수 제거, fold8 가중치는 대안으로 보관
set -e
PY=/Users/jeondonghun/embeded/.venv/bin/python; REPO=/Users/jeondonghun/embeded/team14-embedded-rl; Z=/tmp/pp_diag/$MODEL.zip
cd $REPO
for K in jetson_kit_fold9 jetson_kit_fold9_yolo; do
  [ -f $K/models/actor_weights_fold8.npz ] || git mv $K/models/actor_weights.npz $K/models/actor_weights_fold8.npz
  [ -f $K/models/actor_weights_dst17a.npz ] && git rm -q $K/models/actor_weights_dst17a.npz
  (cd /tmp && $PY /tmp/hs/export_npz.py $Z $REPO/$K/models/actor_weights.npz $REPO/$K/models/actor_weights_fold8.npz | tail -1)
  grep -q "HOLD_RADIAL_SHIFT_M" $K/jetson_runner.py && $PY /tmp/hs/strip_shift.py $K/jetson_runner.py actor_weights_fold8.npz
done
shasum -a 256 jetson_kit_fold9/models/actor_weights*.npz jetson_kit_fold9_yolo/models/actor_weights*.npz
diff jetson_kit_fold9/jetson_runner.py jetson_kit_fold9_yolo/jetson_runner.py || true
