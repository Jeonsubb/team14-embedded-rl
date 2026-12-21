#!/bin/zsh
# 12-12: 학생 빠른 선별. 사용: scr8.sh <tag> -> /tmp/pp_diag/scr8.txt 한 줄 (공식 0~59 정책만, 격자 s1, 구석 8곳)
T=$1; M=/tmp/pp_diag/$T.zip; PY=/Users/jeondonghun/embeded/.venv/bin/python; K=/Users/jeondonghun/embeded/emb_tp_v4_realft
E="OMP_NUM_THREADS=1 EE_CMD_Z_MAX_M=0.09 GRIP_SQ_CAP_RAD=0.09 VIRT_TARGET_Y=-0.040 VIRT_MAX=0.045 VIRT_MAX_FAR=0.070 VIRT_REAL_READY=1"
a=$(cd /tmp && env ${=E} $PY /tmp/pp_scripts/eval_official.py $K $M 0-59 2>&1 | grep -v Warn | tail -2 | tr '\n' ' ')
zsh /tmp/pp_scripts/s1_run.sh $T $M > /dev/null 2>&1
zsh /tmp/pp_scripts/corner_map.sh $T $M > /dev/null 2>&1
echo "$T | 공식0~59 $a | $(grep "^$T " /tmp/pp_diag/s1.txt | tail -1 | cut -d'|' -f2) | 구석 $(grep "^$T " /tmp/pp_diag/cm.txt | tail -1 | cut -d'|' -f2-)" >> /tmp/pp_diag/scr8.txt
