#!/bin/zsh
# 12-11 밤: e3a 선생 증류. 사용: dst7.sh <out_tag> <seed> [W_SAME]
T=$1; S=$2
cd /tmp && env EXPERT=3 TF="" STEPS=20000 SEED=$S INIT=/tmp/pp_diag/dst6_0.zip W_SAME=${3:-1.0} TORCH_THREADS=${TT:-8} \
  /Users/jeondonghun/embeded/.venv/bin/python /tmp/pp_scripts/distill_train.py /tmp/pp_diag/dst6_0.zip /tmp/pp_diag/$T.zip \
  /tmp/pp_diag/rec_t6 /tmp/pp_diag/rec_t6off /tmp/pp_diag/rec_t7e /tmp/pp_diag/rec_t7m /tmp/pp_diag/rec_t7off > /tmp/pp_diag/$T.log 2>&1
echo "$T 끝: $(tail -2 /tmp/pp_diag/$T.log | head -1)"
