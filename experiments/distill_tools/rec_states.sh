#!/bin/zsh
# 12-11 저녁: 증류용 상태 기록 (v13 조건 DR 환경). 사용: rec_states.sh <dir_tag> <model.zip> <TF spec|""> <seed0> <n_default> <n_per_pt>
# TF가 있으면 원래 정책+변환(선생)으로 굴리고, 없으면 주어진 모델(학생)로 굴린다. 기록은 항상 원래 관측.
TAG=$1; M=$2; SPEC=$3; S0=$4; ND=$5; NP=$6
D=/tmp/pp_diag/rec_$TAG; mkdir -p $D
export REC_DIR=$D TEACHER_TF="$SPEC"
[ "$ND" -gt 0 ] && MAP_PTS=none zsh /tmp/pp_scripts/map_run.sh rec_${TAG}_def ready $M $ND $S0
[ "$NP" -gt 0 ] && zsh /tmp/pp_scripts/map_run.sh rec_${TAG}_pts ready $M $NP $((S0+500000))
echo "기록 $(ls $D | wc -l) 회차 -> $D"
