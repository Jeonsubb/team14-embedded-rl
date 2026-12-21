#!/bin/zsh
# 12-12 저녁: 접힌 자세 시작 시간 진단. 사용: fold_cfg.sh <tag> <model> [n_per_pt] ; 추가 환경 변수는 호출 쪽에서 (EE_NEAR_BASE_Z_SLOPE, JOINT_SYNC 등)
/tmp/pp_scripts/map_run.sh $1 fold $2 ${3:-6} 71000
