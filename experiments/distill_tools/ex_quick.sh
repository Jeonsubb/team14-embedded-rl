#!/bin/zsh
# 사용: ex_quick.sh <tag> <model>  (EXPERT, EX_* 전달) -> 공식+실행기 260 + 오른쪽 가장자리 집기 진단 240
T=$1; M=$2
OFFICIAL_ENV=1 MAP_PTS=none zsh /tmp/pp_scripts/map_run.sh offr_$T ready $M 260 0 > /dev/null
a=$(python3 /tmp/pp_scripts/map_sum.py /tmp/pp_diag/map_offr_$T.jsonl | sed -n '1,2p' | tr '\n' ' ')
/tmp/pp_scripts/grasp_tf.sh $T $M "" > /dev/null
b=$(/Users/jeondonghun/embeded/.venv/bin/python /tmp/pp_scripts/grasp_sum.py /tmp/pp_diag/grasp_$T.jsonl | sed -n '1p;5p' | tr '\n' ' ')
echo "$T | $a | 집기 $b"
