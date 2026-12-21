#!/bin/zsh
# 12-11 밤: dst7 후보 평가. 사용: cand7.sh <tag>  -> /tmp/pp_diag/cand7.txt 한 줄
T=$1; M=/tmp/pp_diag/$T.zip; PY=/Users/jeondonghun/embeded/.venv/bin/python; K=/Users/jeondonghun/embeded/emb_tp_v4_realft; O=/tmp/pp_diag/cand7.txt
E="OMP_NUM_THREADS=1 EE_CMD_Z_MAX_M=0.09 GRIP_SQ_CAP_RAD=0.09 VIRT_TARGET_Y=-0.040 VIRT_MAX=0.045 VIRT_MAX_FAR=0.070 VIRT_REAL_READY=1"
a=$(cd /tmp && env ${=E} $PY /tmp/pp_scripts/eval_official.py $K $M 0-59 2>&1 | grep -v Warn | tail -2 | tr '\n' ' ')
if echo "$a" | grep -qE "\((0|1|2|3|4|5|6|7|8|9), "; then echo "$T | 공식0~59 $a | 시드 0~9 실패라 중단" >> $O; exit 0; fi
b=$(cd /tmp && env ${=E} $PY /tmp/pp_scripts/eval_official.py $K $M 60-259 2>&1 | grep -v Warn | tail -1 | grep -o "성공 [0-9]*/[0-9]*")
q=$(cd /tmp && /tmp/pp_scripts/ex_quick.sh $T $M 2>&1 | grep -v Warn | grep -o "A [0-9]*/260\|못 든 회차: [0-9]*" | tr '\n' ' ')
zsh /tmp/pp_scripts/map_run.sh ${T}_s1 ready $M 16 70000 > /dev/null 2>&1; zsh /tmp/pp_scripts/map_run.sh ${T}_s2 ready $M 16 80000 > /dev/null 2>&1
c=$(python3 /tmp/pp_scripts/map_sum.py /tmp/pp_diag/map_${T}_s1.jsonl /tmp/pp_diag/map_${T}_s2.jsonl | grep -o "A [0-9]*/560" | tr '\n' ' ')
zsh /tmp/pp_scripts/map_run.sh fold_$T fold $M 16 > /dev/null 2>&1
f=$(python3 /tmp/pp_scripts/map_sum.py /tmp/pp_diag/map_fold_$T.jsonl | grep -o "A [0-9]*/560")
p=$(cd /tmp && env ${=E} $PY /tmp/pp_scripts/push_stat.py $M 0-199 2>&1 | grep -v Warn | tail -1 | grep -o "들어 올림 [0-9]*/200\|>50mm [0-9]*" | tr '\n' ' ')
echo "$T | 공식0~59 $a | 60~259 $b | 실행기규칙 공식 $q | 지도 $c | 접힌 $f | 밀기 $p" >> $O
