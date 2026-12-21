#!/bin/zsh
# 12-12: 조합 선생(dst7_3 + mode 7, EX_* 는 호출 쪽에서 export)으로 증류용 상태 기록. 사용: rec_t8.sh <tag>
T=$1; export EXPERT=7
M=/tmp/pp_diag/dst7_3.zip
zsh /tmp/pp_scripts/rec_states.sh ${T}m $M "" 940000 0 16
CORN="0.330,-0.060;0.330,-0.045;0.315,-0.060;0.270,-0.060;0.285,-0.060;0.330,0.060;0.270,0.060;0.330,0.045;0.270,-0.045;0.300,-0.060"
MAP_PTS=$CORN zsh /tmp/pp_scripts/rec_states.sh ${T}c $M "" 950000 0 24
mkdir -p /tmp/pp_diag/rec_${T}off; REC_DIR=/tmp/pp_diag/rec_${T}off OFFICIAL_ENV=1 MAP_PTS=none zsh /tmp/pp_scripts/map_run.sh rec_${T}off ready $M 400 30000
mkdir -p /tmp/pp_diag/rec_${T}fold; REC_DIR=/tmp/pp_diag/rec_${T}fold zsh /tmp/pp_scripts/map_run.sh rec_${T}fold fold $M 8 960000
echo "기록 끝 $(ls /tmp/pp_diag/rec_${T}m | wc -l) $(ls /tmp/pp_diag/rec_${T}c | wc -l) $(ls /tmp/pp_diag/rec_${T}off | wc -l) $(ls /tmp/pp_diag/rec_${T}fold | wc -l)"
