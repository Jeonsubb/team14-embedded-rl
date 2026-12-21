#!/bin/zsh
# 12-19: 준비 자세 경유 선생 증류 (dst8_0에서 시작). 사용: dst10.sh <out_tag> <seed> [W_SAME]
T=$1; S=$2
cd /tmp && env TF="" STEPS=${STEPS:-20000} SEED=$S INIT=/tmp/pp_diag/dst8_0.zip W_SAME=${3:-1.0} TORCH_THREADS=${TT:-8} \
  /Users/jeondonghun/embeded/.venv/bin/python /tmp/pp_scripts/distill_train_vr.py /tmp/pp_diag/dst8_0.zip /tmp/pp_diag/$T.zip \
  /tmp/pp_diag/rec_vrf_map /tmp/pp_diag/rec_vrf_def /tmp/pp_diag/rec_vrf_corn /tmp/pp_diag/rec_vrf_off /tmp/pp_diag/rec_vrr_map /tmp/pp_diag/rec_vrr_off > /tmp/pp_diag/$T.log 2>&1
echo "$T 끝: $(grep -E '경유 선생|학습 뒤' /tmp/pp_diag/$T.log | tr '\n' ' ')"
