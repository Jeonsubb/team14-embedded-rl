#!/bin/zsh
# 12-11 낮: 후보 평가 = 공식 0~59 (v13 조건) + 시작 구역 지도 560회 (v13 조건). 사용: cand_map.sh <run@step> ... -> /tmp/pp_diag/cand_map.txt
PY=/Users/jeondonghun/embeded/.venv/bin/python; K=/Users/jeondonghun/embeded/emb_tp_v4_realft; OUT=/tmp/pp_diag/cand_map.txt
for L in "$@"; do
  M=$K/runs/v4_realft_${L%%@*}/ckpt_${L##*@}.zip
  [[ ${L%%@*} == /* ]] && M=${L%%@*}
  o=$(cd /tmp && env OMP_NUM_THREADS=1 EE_CMD_Z_MAX_M=0.09 GRIP_SQ_CAP_RAD=0.09 VIRT_TARGET_Y=-0.040 VIRT_MAX=0.045 VIRT_MAX_FAR=${VIRT_MAX_FAR-0.070} VIRT_REAL_READY=1 $PY /tmp/pp_scripts/eval_official.py $K $M 0-59 2>&1 | grep -v Warn | tail -1)
  tag=$(echo "${MAP_PREFIX:-}$L" | tr '@/' '__')
  EVAL_POOL=${EVAL_POOL:-16} /tmp/pp_scripts/map_run.sh c_$tag ready $M 16 > /dev/null
  s=$($PY /tmp/pp_scripts/map_sum.py /tmp/pp_diag/map_c_$tag.jsonl | grep -E "^== |실패 유형|정지 [0-9]" | tr '\n' ' ' | sed -E 's#== /tmp/pp_diag/map_##')
  echo "$L | $o | $s" >> $OUT
done
