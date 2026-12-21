#!/bin/zsh
# 12-19: 선생 기록 + DAgger 기록으로 증류. 사용: dst11.sh <out_tag> <seed> <dagger rec dirs...>
T=$1; S=$2; shift 2
cd /tmp && env TF="" STEPS=${STEPS:-20000} SEED=$S INIT=/tmp/pp_diag/dst8_0.zip W_SAME=${W_SAME:-1.0} TORCH_THREADS=${TT:-8} \
  /Users/jeondonghun/embeded/.venv/bin/python /tmp/pp_scripts/distill_train_vr.py /tmp/pp_diag/dst8_0.zip /tmp/pp_diag/$T.zip \
  /tmp/pp_diag/rec_vrf_map /tmp/pp_diag/rec_vrf_def /tmp/pp_diag/rec_vrf_corn /tmp/pp_diag/rec_vrf_off /tmp/pp_diag/rec_vrr_map /tmp/pp_diag/rec_vrr_off "$@" > /tmp/pp_diag/$T.log 2>&1
echo "$T 끝: $(grep -E '경유 선생|학습 뒤' /tmp/pp_diag/$T.log | tr '\n' ' ')"
