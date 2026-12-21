#!/bin/zsh
# 12-19: DAgger 기록. 사용: rec_dag.sh <tag> <student.zip> <seed0>
T=$1; M=$2; S0=$3
export STOP_MODE=2 EE_NEAR_BASE_Z_SLOPE=2.0 EVAL_POOL=16 VIA_READY=1 DAGGER=1 VR_TH=${VR_TH:-2.0} VR_STATE=1 VR_LEAD_S=0.6 VR_HO=0.97
S=/tmp/pp_scripts/map_run.sh
CORN="0.330,-0.060;0.330,-0.045;0.315,-0.060;0.270,-0.060;0.285,-0.060;0.330,0.060;0.270,0.060;0.330,0.045;0.270,-0.045;0.300,-0.060"
for t in ${T}_map ${T}_def ${T}_corn; do rm -rf /tmp/pp_diag/rec_$t; mkdir -p /tmp/pp_diag/rec_$t; done
REC_DIR=/tmp/pp_diag/rec_${T}_map zsh $S rec_${T}_map fold $M 8 $S0
REC_DIR=/tmp/pp_diag/rec_${T}_def MAP_PTS=none zsh $S rec_${T}_def fold $M 160 $((S0+50000))
REC_DIR=/tmp/pp_diag/rec_${T}_corn MAP_PTS=$CORN zsh $S rec_${T}_corn fold $M 8 $((S0+60000))
