#!/bin/zsh
# 12-12 밤: 놓기 규칙 선생(dst8_0 + E7_REL) 증류. 사용: dst9.sh <out_tag> <seed> <REL_E> [W_SAME]
T=$1; S=$2
cd /tmp && env EXPERT=7 EX_E7_REC=0 EX_E7_DS=0 EX_E7_RES=0 EX_E7_REL=1 EX_REL_E=$3 TF="" STEPS=${STEPS:-20000} SEED=$S INIT=/tmp/pp_diag/dst8_0.zip W_SAME=${4:-1.0} TORCH_THREADS=${TT:-8} \
  /Users/jeondonghun/embeded/.venv/bin/python /tmp/pp_scripts/distill_train.py /tmp/pp_diag/dst8_0.zip /tmp/pp_diag/$T.zip \
  /tmp/pp_diag/rec_t6 /tmp/pp_diag/rec_t6off /tmp/pp_diag/rec_t7e /tmp/pp_diag/rec_t7m /tmp/pp_diag/rec_t7off \
  /tmp/pp_diag/rec_t8m /tmp/pp_diag/rec_t8c /tmp/pp_diag/rec_t8off /tmp/pp_diag/rec_t8fold \
  /tmp/pp_diag/rec_t9m /tmp/pp_diag/rec_t9c /tmp/pp_diag/rec_t9off /tmp/pp_diag/rec_t9fold > /tmp/pp_diag/$T.log 2>&1
echo "$T 끝: $(grep -E '잔차 보정|학습 뒤' /tmp/pp_diag/$T.log | tr '\n' ' ')"
