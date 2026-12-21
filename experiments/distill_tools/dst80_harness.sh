#!/bin/zsh
# 12-11 밤: dst8_0 키트 하네스 (dst6_0·dst7_0과 같은 조건). 결과 /tmp/pp_diag/dst80_harness.txt
cd /tmp/pp_diag; O=/tmp/pp_diag/dst80_harness.txt; D=/tmp/pp_diag/kit_dst8_0
for js in 0 0.3 0.6; do ORACLE_HOLD=1 RIGID=1 PLAY=1 SAG=1 JITTER_S=$js EDGE_FAR_MAX_DEG=4 HP=12 zsh /tmp/pp_diag/farx_batch.sh fx_dst8_0_j$js $D $D >> $O; done
for js in 0 0.35 0.7; do ORACLE_HOLD=1 RIGID=1 PLAY=1 SAG=1 JITTER_S=$js EDGE_FAR_MAX_DEG=4 HP=12 zsh /tmp/pp_diag/corner4_batch.sh c4_dst8_0_j$js $D $D >> $O; done
ORACLE_HOLD=1 RIGID=1 PLAY=1 SAG=1 HP=12 zsh place_batch.sh pbf_rps_dst8_0 $D $D 200 96 | head -1 >> $O
/Users/jeondonghun/embeded/.venv/bin/python -I /tmp/pp_scripts/pb_margin.py /tmp/pp_diag/batch/pbf_rps_dst8_0 >> $O
ORACLE_HOLD=1 PLAY=1 SAG=1 HP=12 zsh place_batch.sh pbf_soft_dst8_0 $D $D 200 96 | head -1 >> $O
/Users/jeondonghun/embeded/.venv/bin/python -I /tmp/pp_scripts/pb_margin.py /tmp/pp_diag/batch/pbf_soft_dst8_0 >> $O
export YOLO_FAKE=1 ROS_QUEUE=1 LOOP_COST_S=0.06 PUB_DELAY_S=0.1 ORACLE_HOLD=1 PLAY=1 SAG=1
for c in rigid soft; do R=""; [ $c = rigid ] && R=1
  for j in 0 0.005 0.011 0.017 0.023 0.029 0.037 0.043; do
    echo "fold_dst8_0 $c j$j $(RIGID=$R JITTER_S=$j zsh fold_batch3.sh fd_fold_dst8_0_${c}_j$j /tmp/pp_diag/kit_fold_dst8_0 /tmp/pp_diag/kit_fold_dst8_0 | tail -1)" >> $O
  done
done
echo "dst80 harness done" >> $O
# 12-11 밤: 멈춤 판정 변형(--stop-mode 2 기본) 실행기로 같은 가중치
unset YOLO_FAKE ROS_QUEUE LOOP_COST_S PUB_DELAY_S ORACLE_HOLD PLAY SAG
S=/tmp/pp_diag/kit_dst8_0s2
for js in 0 0.35 0.7; do ORACLE_HOLD=1 RIGID=1 PLAY=1 SAG=1 JITTER_S=$js EDGE_FAR_MAX_DEG=4 HP=12 zsh /tmp/pp_diag/corner4_batch.sh c4_dst8_0s2_j$js $D $S >> $O; done
for js in 0 0.3 0.6; do ORACLE_HOLD=1 RIGID=1 PLAY=1 SAG=1 JITTER_S=$js EDGE_FAR_MAX_DEG=4 HP=12 zsh /tmp/pp_diag/farx_batch.sh fx_dst8_0s2_j$js $D $S >> $O; done
ORACLE_HOLD=1 RIGID=1 PLAY=1 SAG=1 HP=12 zsh place_batch.sh pbf_rps_dst8_0s2 $D $S 200 96 | head -1 >> $O
/Users/jeondonghun/embeded/.venv/bin/python -I /tmp/pp_scripts/pb_margin.py /tmp/pp_diag/batch/pbf_rps_dst8_0s2 >> $O
ORACLE_HOLD=1 PLAY=1 SAG=1 HP=12 zsh place_batch.sh pbf_soft_dst8_0s2 $D $S 200 96 | head -1 >> $O
/Users/jeondonghun/embeded/.venv/bin/python -I /tmp/pp_scripts/pb_margin.py /tmp/pp_diag/batch/pbf_soft_dst8_0s2 >> $O
echo "dst80 s2 harness done" >> $O
