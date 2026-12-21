#!/bin/zsh
# 12-19: 준비 자세 경유 선생(접힌 자세 -> 관절 보간으로 준비 자세 -> dst8_0) 기록 + 준비 자세 시작 dst8_0 기록
export STOP_MODE=2 EE_NEAR_BASE_Z_SLOPE=2.0 EVAL_POOL=16 VR_STATE=1 VR_LEAD_S=0.6 VR_HO=0.97
M=/tmp/pp_diag/dst8_0.zip; S=/tmp/pp_scripts/map_run.sh
CORN="0.330,-0.060;0.330,-0.045;0.315,-0.060;0.270,-0.060;0.285,-0.060;0.330,0.060;0.270,0.060;0.330,0.045;0.270,-0.045;0.300,-0.060"
for t in vrf_map vrf_def vrf_corn vrf_off vrr_map vrr_off; do rm -rf /tmp/pp_diag/rec_$t; mkdir -p /tmp/pp_diag/rec_$t; done
REC_DIR=/tmp/pp_diag/rec_vrf_map VIA_READY=1 zsh $S rec_vrf_map fold $M 12 900000
REC_DIR=/tmp/pp_diag/rec_vrf_def VIA_READY=1 MAP_PTS=none zsh $S rec_vrf_def fold $M 240 910000
REC_DIR=/tmp/pp_diag/rec_vrf_corn VIA_READY=1 MAP_PTS=$CORN zsh $S rec_vrf_corn fold $M 12 920000
REC_DIR=/tmp/pp_diag/rec_vrf_off VIA_READY=1 OFFICIAL_ENV=1 MAP_PTS=none zsh $S rec_vrf_off fold $M 120 930000
REC_DIR=/tmp/pp_diag/rec_vrr_map zsh $S rec_vrr_map ready $M 4 940000
REC_DIR=/tmp/pp_diag/rec_vrr_off OFFICIAL_ENV=1 MAP_PTS=none zsh $S rec_vrr_off ready $M 200 950000
for t in vrf_map vrf_def vrf_corn vrf_off vrr_map vrr_off; do echo "rec_$t $(ls /tmp/pp_diag/rec_$t | wc -l)"; done
