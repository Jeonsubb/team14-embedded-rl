#!/bin/zsh
# 12-11 저녁: 증류 후보 추가 확인. 사용: dst_check.sh <model.zip> <label>  -> /tmp/pp_diag/dst_check.txt
M=$1; L=$2; PY=/Users/jeondonghun/embeded/.venv/bin/python; K=/Users/jeondonghun/embeded/emb_tp_v4_realft; O=/tmp/pp_diag/dst_check.txt
o=$(cd /tmp && env OMP_NUM_THREADS=1 EE_CMD_Z_MAX_M=0.09 GRIP_SQ_CAP_RAD=0.09 VIRT_TARGET_Y=-0.040 VIRT_MAX=0.045 VIRT_MAX_FAR=0.070 VIRT_REAL_READY=1 $PY /tmp/pp_scripts/eval_official.py $K $M 60-259 2>&1 | grep -v Warn | tail -1)
echo "$L 공식 60~259: $o" >> $O
zsh /tmp/pp_scripts/map_run.sh ${L}_s2 ready $M 16 80000 > /dev/null
echo "$L 지도 s2: $(python3 /tmp/pp_scripts/map_sum.py /tmp/pp_diag/map_${L}_s2.jsonl | sed -n '1p;8,9p' | tr '\n' ' ')" >> $O
