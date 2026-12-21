#!/bin/zsh
# 12-11 낮: 시작 구역 격자 지도. 사용: map_run.sh <tag> <ready|fold> <model.zip> [n_per_pt] [seed0]
# 결과: /tmp/pp_diag/map_<tag>.jsonl
PY=/Users/jeondonghun/embeded/.venv/bin/python
TAG=$1; MODE=$2; M=$3; N=${4:-16}; S0=${5:-70000}
export OMP_NUM_THREADS=1 EVAL_POOL=${EVAL_POOL:-16} EE_CMD_Z_MAX_M=0.09 GRIP_SQ_CAP_RAD=0.09 VIRT_TARGET_Y=-0.040 VIRT_MAX=0.045 VIRT_MAX_FAR=${VIRT_MAX_FAR-0.070} VIRT_REAL_READY=1 REALFT_POST_S=${REALFT_POST_S_MAP:-40} STALL_HOLD_S=${STALL_HOLD_S-3} REALFT_PLAY=1 REALFT_OCC=1
if [[ $MODE == fold ]]; then K=/Users/jeondonghun/embeded/emb_tp_v4_fold; export OBS_NORM_ORIG=1 FOLD_P=1 EVAL_T=${FOLD_EVAL_T:-29} EE_PITCH_HIGH_RAD=0.88 IK_RETRY=1
else K=${KIT:-/Users/jeondonghun/embeded/emb_tp_v4_realft}; fi
PTS=""
for x in 0.270 0.285 0.300 0.315 0.330; do for y in -0.060 -0.045 -0.030 0.000 0.030 0.045 0.060; do PTS="$PTS;$x,$y"; done; done
if [[ "$MAP_PTS" == none ]]; then unset MAP_PTS; export MAP_TAG=$TAG; else export MAP_PTS=${MAP_PTS:-${PTS#;}} MAP_TAG=$TAG; fi
rm -f /tmp/pp_diag/map_$TAG.jsonl
cd /tmp && $PY /tmp/pp_scripts/eval_map.py $K $M /tmp/pp_diag/map_$TAG.jsonl $S0 $N 2>&1 | grep -v Warn | tail -1
