#!/bin/zsh
# 사용: full_check.sh <tag> <model>  -> 공식 0~59(시드별), 60~259, 지도 s1, s2
T=$1; M=$2; PY=/Users/jeondonghun/embeded/.venv/bin/python; K=/Users/jeondonghun/embeded/emb_tp_v4_realft
E="OMP_NUM_THREADS=1 EE_CMD_Z_MAX_M=0.09 GRIP_SQ_CAP_RAD=0.09 VIRT_TARGET_Y=-0.040 VIRT_MAX=0.045 VIRT_MAX_FAR=0.070 VIRT_REAL_READY=1"
a=$(cd /tmp && env ${=E} $PY /tmp/pp_scripts/eval_official.py $K $M 0-59 2>&1 | grep -v Warn | tail -2 | tr '\n' ' ')
b=$(cd /tmp && env ${=E} $PY /tmp/pp_scripts/eval_official.py $K $M 60-259 2>&1 | grep -v Warn | tail -1)
zsh /tmp/pp_scripts/map_run.sh ${T}_s1 ready $M 16 70000 > /dev/null 2>&1
zsh /tmp/pp_scripts/map_run.sh ${T}_s2 ready $M 16 80000 > /dev/null 2>&1
c=$(python3 /tmp/pp_scripts/map_sum.py /tmp/pp_diag/map_${T}_s1.jsonl /tmp/pp_diag/map_${T}_s2.jsonl | grep "==" | tr '\n' ' ')
echo "$T | 공식0~59 $a | 60~259 $b | $c"
