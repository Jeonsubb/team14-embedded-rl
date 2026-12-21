#!/bin/zsh
# 12-11 밤: 잔차 선생(EXPERT=2) 전체 과제 평가. 사용: ex_eval.sh <tag> <model> (EX_* 환경 변수 그대로 전달)
T=$1; M=$2
OFFICIAL_ENV=1 MAP_PTS=none zsh /tmp/pp_scripts/map_run.sh offr_$T ready $M 260 0 > /dev/null
echo "offr_$T $(python3 /tmp/pp_scripts/map_sum.py /tmp/pp_diag/map_offr_$T.jsonl | sed -n '1,2p' | tr '\n' ' ')"
zsh /tmp/pp_scripts/map_run.sh ${T}_s1 ready $M 16 70000 > /dev/null
echo "${T}_s1 $(python3 /tmp/pp_scripts/map_sum.py /tmp/pp_diag/map_${T}_s1.jsonl | sed -n '1p' )"
zsh /tmp/pp_scripts/map_run.sh ${T}_s2 ready $M 16 80000 > /dev/null
echo "${T}_s2 $(python3 /tmp/pp_scripts/map_sum.py /tmp/pp_diag/map_${T}_s2.jsonl | sed -n '1p' )"
echo DONE
