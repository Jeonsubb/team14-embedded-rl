#!/bin/zsh
# 사용: grasp_tf.sh <tag> <model> <TF spec|""> [seed0]  -> /tmp/pp_diag/grasp_<tag>.jsonl (오른쪽 가장자리 20점 x 12, DR)
PTS=""; for x in 0.300 0.310 0.320 0.330; do for y in -0.040 -0.045 -0.050 -0.055 -0.060; do PTS="$PTS;$x,$y"; done; done
env OMP_NUM_THREADS=1 MAP_PTS=${PTS#;} TEACHER_TF="$3" STALL_HOLD_S=3 EE_CMD_Z_MAX_M=0.09 GRIP_SQ_CAP_RAD=0.09 VIRT_TARGET_Y=-0.040 VIRT_MAX=0.045 VIRT_MAX_FAR=0.070 VIRT_REAL_READY=1 REALFT_POST_S=40 REALFT_PLAY=1 REALFT_OCC=1 /Users/jeondonghun/embeded/.venv/bin/python /tmp/pp_scripts/diag_grasp.py /Users/jeondonghun/embeded/emb_tp_v4_realft $2 /tmp/pp_diag/grasp_$1.jsonl ${4:-300000} 12 2>&1 | grep -v Warn | tail -1
