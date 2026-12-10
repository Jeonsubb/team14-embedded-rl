#!/bin/zsh
# 사용: run_stage3_gradual.sh <prefix> <resume.zip> <seed>
#  3a: 센서 잡음 + 접촉/마찰/질량/속도 DR (dr_level 1) + 역방향 커리큘럼 0.25->0  (200k)
#  3b: 3a best에서 Lab 410 서보 지연·유격·처짐 + 작업판 위치 + 관측 오프셋까지 (dr_level 2) (400k)
set -e
cd "${0:A:h}/.."   # repo root
mkdir -p runs
PY=${PY:-python}
P=$1; R=$2; S=$3
COMMON=(--algo sac --obs-mode dict --action-mode ee_delta --n-envs 8 --curriculum 1.0 --eval-curriculum 1.0
  --reverse-mode mix --train-duration 24.0 --eval-duration 30.0 --eval-freq 50000 --eval-episodes 20
  --xy-noise 0.003 --obs-delay 1 --obs-delay-max 2 --cam-stride-max 2 --parallax-scale 1.0 --occlusion-prob 0.10 --q-noise 0.003
  --domain-rand --gamma 0.99 --lr 1.0e-4 --batch-size 512 --buffer-size 500000 --grad-steps 6 --learning-starts 10000
  --floor-col-pen -0.50 --slide-weight -120.0)
$PY -u -m src.train --run-name ${P}_g3a "${COMMON[@]}" --resume $R --steps 200000 --dr-level 1 \
  --reverse-prob 0.25 --reverse-prob-end 0.0 --reverse-anneal-steps 120000 --seed $S > runs/${P}_g3a.log 2>&1
$PY -u -m src.train --run-name ${P}_g3b "${COMMON[@]}" --resume runs/${P}_g3a/best_model.zip --steps 400000 --dr-level 2 \
  --reverse-prob 0.15 --reverse-prob-end 0.0 --reverse-anneal-steps 100000 --seed $((S+1)) > runs/${P}_g3b.log 2>&1
echo GRADUAL_DONE $P
