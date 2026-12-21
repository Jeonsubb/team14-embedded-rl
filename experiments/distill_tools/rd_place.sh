#!/bin/zsh
# 12-12 저녁: --loop-dt real 놓기 하네스 96회 (준비 자세 v16 rd, 접힌 자세 s2/rd) -> /tmp/pp_diag/rd_place.txt
cd /tmp/pp_diag; O=/tmp/pp_diag/rd_place.txt; D0=/tmp/pp_diag/kit_dst8_0; D1=/tmp/pp_diag/kit_dst8_0rd; F0=/tmp/pp_diag/kit_fold_dst8_0s2; F1=/tmp/pp_diag/kit_fold_dst8_0rd
PB=/tmp/pp_scripts/pb_margin.py; PY=/Users/jeondonghun/embeded/.venv/bin/python
for spec in "pbf_rps_dst8_0rd:$D0:$D1:1" "pbf_soft_dst8_0rd:$D0:$D1:" "pbF_rps_s2:$F0:$F0:1" "pbF_rps_rd:$F1:$F1:1" "pbF_soft_s2:$F0:$F0:" "pbF_soft_rd:$F1:$F1:"; do
  IFS=: read t k r rig <<< "$spec"
  ORACLE_HOLD=1 RIGID=$rig PLAY=1 SAG=1 HP=16 zsh place_batch.sh $t $k $r 200 96 | head -1 >> $O
  $PY -I $PB /tmp/pp_diag/batch/$t >> $O
done
echo "rd place done" >> $O
