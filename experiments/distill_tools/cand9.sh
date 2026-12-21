#!/bin/zsh
# 12-12 밤: dst9 후보 평가 (실행기 정지 2, 접힌 자세는 키트와 같은 EE_NEAR_BASE 2.0). 사용: cand9.sh <tag> -> /tmp/pp_diag/cand9.txt 한 줄
# 비교 기준 dst8_0 같은 조건: 격자 s1 532, s2 540, 접힌 521(inh_fold), offr(정지 2) 257
T=$1; M=/tmp/pp_diag/$T.zip; PY=/Users/jeondonghun/embeded/.venv/bin/python; K=/Users/jeondonghun/embeded/emb_tp_v4_realft; O=/tmp/pp_diag/cand9.txt
E="OMP_NUM_THREADS=1 EE_CMD_Z_MAX_M=0.09 GRIP_SQ_CAP_RAD=0.09 VIRT_TARGET_Y=-0.040 VIRT_MAX=0.045 VIRT_MAX_FAR=0.070 VIRT_REAL_READY=1"
a=$(cd /tmp && env ${=E} $PY /tmp/pp_scripts/eval_official.py $K $M 0-59 2>&1 | grep -v Warn | tail -2 | tr '\n' ' ')
if echo "$a" | grep -qE "\((0|1|2|3|4|5|6|7|8|9), "; then echo "$T | 공식0~59 $a | 시드 0~9 실패라 중단" >> $O; exit 0; fi
export STOP_MODE=2
zsh /tmp/pp_scripts/map_run.sh c9_${T}_s1 ready $M 16 70000 > /dev/null 2>&1; zsh /tmp/pp_scripts/map_run.sh c9_${T}_s2 ready $M 16 80000 > /dev/null 2>&1
c=$(python3 /tmp/pp_scripts/map_sum.py /tmp/pp_diag/map_c9_${T}_s1.jsonl /tmp/pp_diag/map_c9_${T}_s2.jsonl | grep -o "A [0-9]*/560" | tr '\n' ' ')
EE_NEAR_BASE_Z_SLOPE=2.0 zsh /tmp/pp_scripts/map_run.sh c9_fold_$T fold $M 16 70000 > /dev/null 2>&1
f=$(python3 /tmp/pp_scripts/appr_sum.py /tmp/pp_diag/map_c9_fold_$T.jsonl | head -1 | cut -d: -f2-)
OFFICIAL_ENV=1 MAP_PTS=none zsh /tmp/pp_scripts/map_run.sh c9_offr_$T ready $M 260 0 > /dev/null 2>&1
q=$(python3 /tmp/pp_scripts/map_sum.py /tmp/pp_diag/map_c9_offr_$T.jsonl | head -1 | grep -o "A [0-9]*/260")
b=$(cd /tmp && env ${=E} $PY /tmp/pp_scripts/eval_official.py $K $M 60-259 2>&1 | grep -v Warn | tail -1 | grep -o "성공 [0-9]*/[0-9]*")
echo "$T | 공식0~59 $a | 60~259 $b | 실행기규칙 공식 $q | 지도 $c | 접힌 $f" >> $O
