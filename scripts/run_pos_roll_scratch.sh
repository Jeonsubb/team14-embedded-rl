#!/bin/zsh
# 양수 손목 분기 + Lab 410 DR: 1~3단계 처음부터 학습 (원래 run_v4_pipeline.sh와 같은 인자, 3단계만 새 DR)
set -e
cd "${0:A:h}/.."   # repo root
mkdir -p runs
PY=${PY:-python}
$PY -u -m src.train --run-name v4_pos_g1 --algo sac --obs-mode dict --action-mode ee_delta \
  --steps 500000 --n-envs 8 --curriculum 0.25 --eval-curriculum 0.25 \
  --reverse-prob 0.40 --reverse-prob-end 0.00 --reverse-anneal-steps 300000 --reverse-mode mix \
  --train-duration 24.0 --eval-duration 30.0 --eval-freq 50000 --eval-episodes 10 \
  --gamma 0.99 --lr 3e-4 --batch-size 512 --buffer-size 600000 --grad-steps 8 --learning-starts 5000 \
  --floor-col-pen -0.25 --slide-weight -15.0 --seed 42 > runs/v4_pos_g1.log 2>&1
$PY -u -m src.train --run-name v4_pos_g2 --algo sac --obs-mode dict --action-mode ee_delta \
  --resume runs/v4_pos_g1/best_model.zip --steps 450000 --n-envs 8 --curriculum 1.0 --eval-curriculum 1.0 \
  --reverse-prob 0.0 --train-duration 24.0 --eval-duration 30.0 --eval-freq 50000 --eval-episodes 20 \
  --gamma 0.99 --lr 1.5e-4 --batch-size 512 --buffer-size 500000 --grad-steps 6 --learning-starts 10000 \
  --floor-col-pen -0.45 --slide-weight -120.0 --seed 102 > runs/v4_pos_g2.log 2>&1
$PY -u -m src.train --run-name v4_pos_g3 --algo sac --obs-mode dict --action-mode ee_delta \
  --resume runs/v4_pos_g2/best_model.zip --steps 500000 --n-envs 8 --curriculum 1.0 --eval-curriculum 1.0 \
  --reverse-prob 0.0 --train-duration 24.0 --eval-duration 30.0 --eval-freq 50000 --eval-episodes 20 \
  --xy-noise 0.003 --obs-delay 1 --obs-delay-max 2 --cam-stride-max 2 \
  --parallax-scale 1.0 --occlusion-prob 0.10 --q-noise 0.003 --domain-rand \
  --gamma 0.99 --lr 1.0e-4 --batch-size 512 --buffer-size 500000 --grad-steps 6 --learning-starts 10000 \
  --floor-col-pen -0.50 --slide-weight -120.0 --seed 203 > runs/v4_pos_g3.log 2>&1
echo SCRATCH_PIPELINE_DONE
