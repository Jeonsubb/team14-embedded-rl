#!/bin/zsh
# 12-11 밤: e3a 선생(dst6_0 + 가장자리 잔차 + 회복)으로 증류용 상태 기록
export EXPERT=3
M=/tmp/pp_diag/dst6_0.zip
EDGE=""; for x in 0.300 0.310 0.320 0.330; do for y in -0.040 -0.045 -0.050 -0.055 -0.060; do EDGE="$EDGE;$x,$y"; done; done
MAP_PTS=${EDGE#;} zsh /tmp/pp_scripts/rec_states.sh t7e $M "" 900000 0 16
zsh /tmp/pp_scripts/rec_states.sh t7m $M "" 910000 200 8
mkdir -p /tmp/pp_diag/rec_t7off; REC_DIR=/tmp/pp_diag/rec_t7off OFFICIAL_ENV=1 MAP_PTS=none zsh /tmp/pp_scripts/map_run.sh rec_t7off ready $M 400 20000
echo "공식 기록 $(ls /tmp/pp_diag/rec_t7off | wc -l)"
echo REC_T7_DONE
