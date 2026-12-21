#!/bin/zsh
# 12-12 저녁: 보정 오차 민감도 (준비 자세 키트 환경 realft, dst8_0, 실행기 정지 2). 결과 /tmp/pp_diag/calib_sens.txt
M=${1:-/tmp/pp_diag/dst8_0.zip}; N=${2:-8}; S0=${3:-72000}
O=/tmp/pp_diag/calib_sens.txt
for cfg in "base::" "gx+5:GOAL_OBS_SHIFT:0.005,0" "gx-5:GOAL_OBS_SHIFT:-0.005,0" "gy+5:GOAL_OBS_SHIFT:0,0.005" "gy-5:GOAL_OBS_SHIFT:0,-0.005" \
           "cx+5:CUBE_OBS_BIAS:0.005,0" "cx-5:CUBE_OBS_BIAS:-0.005,0" "cy+5:CUBE_OBS_BIAS:0,0.005" "cy-5:CUBE_OBS_BIAS:0,-0.005"; do
  name=${cfg%%:*}; rest=${cfg#*:}; var=${rest%%:*}; val=${rest#*:}
  t=cs_${name}
  if [[ -n $var ]]; then env $var=$val STOP_MODE=2 zsh /tmp/pp_scripts/map_run.sh $t ready $M $N $S0 > /dev/null
  else STOP_MODE=2 zsh /tmp/pp_scripts/map_run.sh $t ready $M $N $S0 > /dev/null; fi
  echo "== $t $(python3 /tmp/pp_scripts/appr_sum.py /tmp/pp_diag/map_$t.jsonl | head -1)" >> $O
done
echo "calib_sens done" >> $O
