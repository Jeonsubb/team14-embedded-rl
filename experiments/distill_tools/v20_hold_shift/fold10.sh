#!/bin/zsh
# 12-20 fold10: 놓기 보정을 정책 안으로 증류. 선생 = fold8(dst16_c) + 쥔 동안 큐브 관측 반지름 방향 HS m (실행기 --hold-shift-mm와 같은 변환)
# 1) 선생으로 기록(쥔 상태 hf 함께) -> 2) 학생 증류(쥔 표본만 선생 관측 변환, 나머지는 fold8 그대로) -> 3) 시뮬 평가 ev17 -> 4) 하네스 86회 (실행기 보정 끔)
HS=${HS:-0.0045}; TAG=${TAG:-hs}
export STOP_MODE=2 EE_NEAR_BASE_Z_SLOPE=2.0 EVAL_POOL=16
M=/tmp/pp_diag/dst16_c.zip; S=/tmp/pp_scripts/map_run.sh; PY=/Users/jeondonghun/embeded/.venv/bin/python; D=/tmp/pp_diag
CORN="0.330,-0.060;0.330,-0.045;0.315,-0.060;0.270,-0.060;0.285,-0.060;0.330,0.060;0.270,0.060;0.330,0.045;0.270,-0.045;0.300,-0.060"
for t in map def corn off y45 yn45 rmap; do rm -rf $D/rec_${TAG}_$t; mkdir -p $D/rec_${TAG}_$t; done
export HOLD_SHIFT_M=$HS
REC_DIR=$D/rec_${TAG}_map zsh $S r${TAG}_map fold $M 12 400000 | grep MAP
REC_DIR=$D/rec_${TAG}_def MAP_PTS=none zsh $S r${TAG}_def fold $M 240 410000 | grep MAP
REC_DIR=$D/rec_${TAG}_corn MAP_PTS=$CORN zsh $S r${TAG}_corn fold $M 16 420000 | grep MAP
REC_DIR=$D/rec_${TAG}_off OFFICIAL_ENV=1 MAP_PTS=none zsh $S r${TAG}_off fold $M 160 430000 | grep MAP
REC_DIR=$D/rec_${TAG}_y45 YAW_FIX=0.785 zsh $S r${TAG}_y45 fold $M 6 440000 | grep MAP
REC_DIR=$D/rec_${TAG}_yn45 YAW_FIX=-0.785 zsh $S r${TAG}_yn45 fold $M 6 450000 | grep MAP
REC_DIR=$D/rec_${TAG}_rmap zsh $S r${TAG}_rmap ready $M 4 460000 | grep MAP
unset HOLD_SHIFT_M
R=""; for t in map def corn off y45 yn45 rmap; do R="$R $D/rec_${TAG}_$t"; echo "rec_${TAG}_$t $(ls $D/rec_${TAG}_$t | wc -l)"; done
for x in a:1 b:2 c:3; do N=${TAG}_${x%%:*}; SD=${x##*:}
  (cd /tmp && env TF="" HS_R=$HS STEPS=20000 SEED=$SD INIT=$M W_SAME=1.0 TORCH_THREADS=5 $PY /tmp/pp_scripts/distill_train_vr.py $M $D/$N.zip ${=R} > $D/$N.log 2>&1; \
    echo "$N 끝: $(grep -E '쥔 표본|변환으로|학습 뒤' $D/$N.log | tr '\n' ' ')") &
done; wait
for x in a b c; do echo "== ev ${TAG}_$x"; zsh /tmp/pp_scripts/ev17.sh ${TAG}$x $D/${TAG}_$x.zip; done
$PY /tmp/hs/e17sum.py base hs45b ${TAG}a ${TAG}b ${TAG}c
# 하네스: 학생 가중치, 실행기 보정 끔, YOLO만 / YOLO+HSV
[ -f /tmp/rl_ana/hhsv0/ALL_DONE ] || OUT=/tmp/rl_ana/hhsv0 LABEL=f80 KIT=/Users/jeondonghun/embeded/team14-embedded-rl/jetson_kit_fold9 HOLD_SHIFT_MM=0 VISION=yolo_hsv P=16 zsh /tmp/rl_ana/hall.sh
for x in a b c; do K=/tmp/rl_ana/kit_${TAG}$x; rm -rf $K; cp -R /Users/jeondonghun/embeded/team14-embedded-rl/jetson_kit_fold9 $K; rm -rf $K/logs $K/__pycache__
  (cd /tmp && $PY /tmp/hs/export_npz.py $D/${TAG}_$x.zip $K/models/actor_weights.npz $K/models/actor_weights.npz | tail -1)
  OUT=/tmp/rl_ana/h${TAG}${x}y LABEL=${TAG}${x}y KIT=$K HOLD_SHIFT_MM=0 VISION=yolo P=16 zsh /tmp/rl_ana/hall.sh
  OUT=/tmp/rl_ana/h${TAG}${x}h LABEL=${TAG}${x}h KIT=$K HOLD_SHIFT_MM=0 VISION=yolo_hsv P=16 zsh /tmp/rl_ana/hall.sh
done
cd /tmp/rl_ana && $PY hsum.py hyo:yo hyo0:yo0 hhsv:f8s hhsv0:f80 $(for x in a b c; do echo -n "h${TAG}${x}y:${TAG}${x}y h${TAG}${x}h:${TAG}${x}h "; done) 2>&1 | grep -v "changed"
echo FOLD10_DONE
