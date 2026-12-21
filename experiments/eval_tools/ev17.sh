#!/bin/zsh
# 12-19 밤 fold9 후보 평가: 지도 420 + 공식 200 + 모서리 120 + 45도 고정 280. 사용: ev17.sh <tag> <model.zip>
export STOP_MODE=2 EE_NEAR_BASE_Z_SLOPE=2.0 EVAL_POOL=${EVAL_POOL:-16}
T=$1; M=$2; S=/tmp/pp_scripts/map_run.sh
CORN="0.330,-0.060;0.330,-0.045;0.315,-0.060;0.270,-0.060;0.285,-0.060;0.330,0.060;0.270,0.060;0.330,0.045;0.270,-0.045;0.300,-0.060"
zsh $S e17m_$T fold $M 12 300000 | grep MAP
OFFICIAL_ENV=1 MAP_PTS=none zsh $S e17o_$T fold $M 200 500000 | grep MAP
MAP_PTS=$CORN zsh $S e17c_$T fold $M 12 520000 | grep MAP
YAW_FIX=0.785 zsh $S e17y_$T fold $M 4 540000 | grep MAP
YAW_FIX=-0.785 zsh $S e17n_$T fold $M 4 560000 | grep MAP
