#!/bin/zsh
# 실물 맞춤 이어 학습: 400k에서 시작, 실물 정지 마찰(유격) + 집게 가림 + 목표 중심 보너스
cd "${0:A:h}/.."   # repo root
PY=${PY:-python}
mkdir -p runs
export REALFT_PLAY=${REALFT_PLAY:-1} REALFT_OCC=${REALFT_OCC:-1} REALFT_CENTER=${REALFT_CENTER:-15}
RUN=${RUN:-v4_realft_c15}
$PY -u -m src.train --run-name $RUN --algo sac --obs-mode dict --action-mode ee_delta --n-envs 8 --curriculum 1.0 --eval-curriculum 1.0 \
  --reverse-mode mix --train-duration 24.0 --eval-duration 30.0 --eval-freq ${EVAL_FREQ:-50000} --eval-episodes 20 \
  --xy-noise 0.003 --obs-delay 1 --obs-delay-max 2 --cam-stride-max 2 --parallax-scale 1.0 --occlusion-prob 0.10 --q-noise 0.003 \
  --domain-rand --gamma 0.99 --lr ${LR:-1.0e-4} --batch-size 512 --buffer-size 500000 --grad-steps ${GRAD_STEPS:-6} --learning-starts ${LEARNING_STARTS:-10000} \
  --floor-col-pen -0.50 --slide-weight -120.0 \
  --resume ${RESUME:-runs/v4_pos_g3b_cur/ckpt_400000.zip} --steps ${STEPS:-250000} --dr-level 2 --dr-scale-start 1.0 \
  --reverse-prob 0.20 --reverse-prob-end 0.0 --reverse-anneal-steps 100000 --seed ${SEED:-707} > runs/$RUN.log 2>&1
echo "DONE $RUN"
