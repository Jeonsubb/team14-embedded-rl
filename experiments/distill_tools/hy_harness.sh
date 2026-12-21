#!/bin/zsh
# 12-12 저녁: 실행기 --loop-dt hybrid 하네스 (rd_harness + rd_place와 같은 조건) -> /tmp/pp_diag/hy_harness.txt
cd /tmp/pp_diag; O=/tmp/pp_diag/hy_harness.txt
F1=/tmp/pp_diag/kit_fold_dst8_0hy; D0=/tmp/pp_diag/kit_dst8_0; D1=/tmp/pp_diag/kit_dst8_0hy
PB=/tmp/pp_scripts/pb_margin.py; PY=/Users/jeondonghun/embeded/.venv/bin/python
for js in 0 0.35 0.7; do ORACLE_HOLD=1 RIGID=1 PLAY=1 SAG=1 JITTER_S=$js EDGE_FAR_MAX_DEG=4 HP=12 zsh /tmp/pp_diag/corner4_batch.sh c4f_hy_j$js $F1 $F1 >> $O; done
for js in 0 0.3 0.6; do ORACLE_HOLD=1 RIGID=1 PLAY=1 SAG=1 JITTER_S=$js EDGE_FAR_MAX_DEG=4 HP=12 zsh /tmp/pp_diag/farx_batch.sh fxf_hy_j$js $F1 $F1 >> $O; done
for js in 0 0.35 0.7; do ORACLE_HOLD=1 RIGID=1 PLAY=1 SAG=1 JITTER_S=$js EDGE_FAR_MAX_DEG=4 HP=12 zsh /tmp/pp_diag/corner4_batch.sh c4_dst8_0hy_j$js $D0 $D1 >> $O; done
for js in 0 0.3 0.6; do ORACLE_HOLD=1 RIGID=1 PLAY=1 SAG=1 JITTER_S=$js EDGE_FAR_MAX_DEG=4 HP=12 zsh /tmp/pp_diag/farx_batch.sh fx_dst8_0hy_j$js $D0 $D1 >> $O; done
for spec in "pbf_rps_dst8_0hy:$D0:$D1:1" "pbf_soft_dst8_0hy:$D0:$D1:" "pbF_rps_hy:$F1:$F1:1" "pbF_soft_hy:$F1:$F1:"; do
  IFS=: read t k r rig <<< "$spec"
  ORACLE_HOLD=1 RIGID=$rig PLAY=1 SAG=1 HP=16 zsh place_batch.sh $t $k $r 200 96 | head -1 >> $O
  $PY -I $PB /tmp/pp_diag/batch/$t >> $O
done
(export YOLO_FAKE=1 ROS_QUEUE=1 LOOP_COST_S=0.06 PUB_DELAY_S=0.1 ORACLE_HOLD=1 PLAY=1 SAG=1
for c in rigid soft; do R=""; [ $c = rigid ] && R=1
  for j in 0 0.005 0.011 0.017 0.023 0.029 0.037 0.043; do
    echo "fold_hy $c j$j $(RIGID=$R JITTER_S=$j zsh fold_batch3.sh fd_fold_dst8_0hy_${c}_j$j $F1 $F1 | tail -1)" >> $O
  done
done)
echo "hy harness done" >> $O
