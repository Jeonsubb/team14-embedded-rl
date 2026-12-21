#!/bin/zsh
# 12-12 저녁: 실행기 --loop-dt real(실제 루프 주기로 관절 속도 제한) 하네스 비교 -> /tmp/pp_diag/rd_harness.txt
cd /tmp/pp_diag; O=/tmp/pp_diag/rd_harness.txt
F0=/tmp/pp_diag/kit_fold_dst8_0s2; F1=/tmp/pp_diag/kit_fold_dst8_0rd; D0=/tmp/pp_diag/kit_dst8_0; D1=/tmp/pp_diag/kit_dst8_0rd
# 1) 접힌 자세 키트, 공식 시드 0~9 (실물 유사 조건), 기존 s2 결과와 같은 16조건
(export YOLO_FAKE=1 ROS_QUEUE=1 LOOP_COST_S=0.06 PUB_DELAY_S=0.1 ORACLE_HOLD=1 PLAY=1 SAG=1
for c in rigid soft; do R=""; [ $c = rigid ] && R=1
  for j in 0 0.005 0.011 0.017 0.023 0.029 0.037 0.043; do
    echo "fold_rd $c j$j $(RIGID=$R JITTER_S=$j zsh fold_batch3.sh fd_fold_dst8_0rd_${c}_j$j $F1 $F1 | tail -1)" >> $O
  done
done)
# 2) 접힌 자세 키트, 네 구석·먼 오른쪽 (s2 / rd)
for js in 0 0.35 0.7; do ORACLE_HOLD=1 RIGID=1 PLAY=1 SAG=1 JITTER_S=$js EDGE_FAR_MAX_DEG=4 HP=12 zsh /tmp/pp_diag/corner4_batch.sh c4f_s2_j$js $F0 $F0 >> $O
                         ORACLE_HOLD=1 RIGID=1 PLAY=1 SAG=1 JITTER_S=$js EDGE_FAR_MAX_DEG=4 HP=12 zsh /tmp/pp_diag/corner4_batch.sh c4f_rd_j$js $F1 $F1 >> $O; done
for js in 0 0.3 0.6; do ORACLE_HOLD=1 RIGID=1 PLAY=1 SAG=1 JITTER_S=$js EDGE_FAR_MAX_DEG=4 HP=12 zsh /tmp/pp_diag/farx_batch.sh fxf_s2_j$js $F0 $F0 >> $O
                        ORACLE_HOLD=1 RIGID=1 PLAY=1 SAG=1 JITTER_S=$js EDGE_FAR_MAX_DEG=4 HP=12 zsh /tmp/pp_diag/farx_batch.sh fxf_rd_j$js $F1 $F1 >> $O; done
# 3) 준비 자세 키트 v16, 네 구석·먼 오른쪽 rd (s2 결과는 c4_dst8_0s2_j*, fx_dst8_0s2_j*)
for js in 0 0.35 0.7; do ORACLE_HOLD=1 RIGID=1 PLAY=1 SAG=1 JITTER_S=$js EDGE_FAR_MAX_DEG=4 HP=12 zsh /tmp/pp_diag/corner4_batch.sh c4_dst8_0rd_j$js $D0 $D1 >> $O; done
for js in 0 0.3 0.6; do ORACLE_HOLD=1 RIGID=1 PLAY=1 SAG=1 JITTER_S=$js EDGE_FAR_MAX_DEG=4 HP=12 zsh /tmp/pp_diag/farx_batch.sh fx_dst8_0rd_j$js $D0 $D1 >> $O; done
echo "rd harness done" >> $O
