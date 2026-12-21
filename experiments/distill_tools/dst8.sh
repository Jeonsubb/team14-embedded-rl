#!/bin/zsh
# 12-12: 조합 선생(dst7_3 + mode 7) 증류. EX_* 는 호출 쪽에서 export. 사용: dst8.sh <out_tag> <seed> <rec_tag> [W_SAME]
T=$1; S=$2; RT=$3
cd /tmp && env EXPERT=7 TF="" STEPS=${STEPS:-20000} SEED=$S INIT=/tmp/pp_diag/dst7_3.zip W_SAME=${4:-1.0} TORCH_THREADS=${TT:-8} \
  /Users/jeondonghun/embeded/.venv/bin/python /tmp/pp_scripts/distill_train.py /tmp/pp_diag/dst7_3.zip /tmp/pp_diag/$T.zip \
  /tmp/pp_diag/rec_t6 /tmp/pp_diag/rec_t6off /tmp/pp_diag/rec_t7e /tmp/pp_diag/rec_t7m /tmp/pp_diag/rec_t7off \
  /tmp/pp_diag/rec_${RT}m /tmp/pp_diag/rec_${RT}c /tmp/pp_diag/rec_${RT}off /tmp/pp_diag/rec_${RT}fold > /tmp/pp_diag/$T.log 2>&1
echo "$T 끝: $(grep -E '잔차 보정|학습 뒤' /tmp/pp_diag/$T.log | tr '\n' ' ')"
