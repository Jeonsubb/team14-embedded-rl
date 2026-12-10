#!/bin/zsh
# 사용: run_3b_cur.sh <run-name> <resume.zip> <seed> [기다릴 이전 run 이름]
cd "${0:A:h}/.."   # repo root
PY=${PY:-python}
mkdir -p runs
RUN=$1; R=$2; S=$3; WAIT=$4
if [ -n "$WAIT" ]; then
  until grep -q "Finished training" runs/$WAIT.log; do
    if ! pgrep -f "run-name $WAIT " >/dev/null; then echo "WAIT_PROCESS_GONE $WAIT"; exit 1; fi
    sleep 30
  done
fi
$PY -u -m src.train --run-name $RUN --algo sac --obs-mode dict --action-mode ee_delta --n-envs 8 --curriculum 1.0 --eval-curriculum 1.0 \
  --reverse-mode mix --train-duration 24.0 --eval-duration 30.0 --eval-freq 50000 --eval-episodes 20 \
  --xy-noise 0.003 --obs-delay 1 --obs-delay-max 2 --cam-stride-max 2 --parallax-scale 1.0 --occlusion-prob 0.10 --q-noise 0.003 \
  --domain-rand --gamma 0.99 --lr 1.0e-4 --batch-size 512 --buffer-size 500000 --grad-steps 6 --learning-starts 10000 \
  --floor-col-pen -0.50 --slide-weight -120.0 \
  --resume $R --steps 450000 --dr-level 2 --dr-scale-start 0.2 --dr-anneal-steps 250000 \
  --reverse-prob 0.20 --reverse-prob-end 0.0 --reverse-anneal-steps 150000 --seed $S > runs/$RUN.log 2>&1
echo "DONE $RUN"
