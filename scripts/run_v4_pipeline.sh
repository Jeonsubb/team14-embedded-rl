#!/usr/bin/env bash
# WSL / Linux one-click V4 pipeline runner
# Usage:
#   ./scripts/run_v4_pipeline.sh test
#   ./scripts/run_v4_pipeline.sh eval   [model.zip]
#   ./scripts/run_v4_pipeline.sh video  [model.zip] [out.mp4]
#   ./scripts/run_v4_pipeline.sh stress45 [model.zip]
#   ./scripts/run_v4_pipeline.sh stage1 [run_name]
#   ./scripts/run_v4_pipeline.sh stage2 [resume_model.zip] [run_name]
#   ./scripts/run_v4_pipeline.sh stage3 [resume_model.zip] [run_name]
#   ./scripts/run_v4_pipeline.sh train_all
#   ./scripts/run_v4_pipeline.sh export [model.zip] [out_jetson_dir]
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

CMD="${1:-help}"
DEFAULT_MODEL="pretrained/v4/stage3_dr_best.zip"

case "$CMD" in
  test)
    echo "=== [Gate 0] Running 10 unit & parity tests ==="
    python3 -m pytest -v tests/test_env.py
    echo "=== [Jetson Self-Test] Checking embedded 48D Jetson kit ==="
    python3 jetson_kit/jetson_runner.py --self-test
    ;;

  eval)
    MODEL="${2:-$DEFAULT_MODEL}"
    echo "=== Auditing Official Seed 0-9 (real rendered top_view RGB) on $MODEL ==="
    python3 -u scripts/diagnose_quality.py "$MODEL" --start-seed 0 --n 10 --cur 1.0 --vision rgb
    echo "=== Auditing Dev 20 Extreme Slow-Jetson Stress (10Hz + 150ms + 4mm + 0.004rad) ==="
    python3 -u scripts/diagnose_quality.py "$MODEL" --start-seed 20000 --n 20 --cur 1.0 --vision exact_xy \
      --xy-noise 0.004 --delay 2 --delay-max 3 --stride 2 --q-noise 0.004 --parallax 1.0 --occ 0.10
    ;;

  video)
    MODEL="${2:-$DEFAULT_MODEL}"
    OUT_MP4="${3:-results/official_seed0_9_rgb_dualview.mp4}"
    mkdir -p "$(dirname "$OUT_MP4")"
    OUT_JSON="${OUT_MP4%.mp4}.json"
    echo "=== Recording Official Seed 0-9 unedited 1.0x dual-view MP4 -> $OUT_MP4 ==="
    python3 -u -m src.evaluate --model "$MODEL" --algo sac --action-mode ee_delta \
      --vision rgb --suite submission --count 10 --curriculum 1.0 \
      --out "$OUT_JSON" --record "$OUT_MP4"
    ;;

  stress45)
    MODEL="${2:-$DEFAULT_MODEL}"
    mkdir -p results
    echo "=== Running 54-case 9-position x 6-angle stress grid ==="
    python3 -u scripts/test_rotated45.py --model "$MODEL" --mode grid
    echo "=== Recording 12-case 45-deg real RGB dual-view MP4 -> results/rotated45_rgb_dualview.mp4 ==="
    python3 -u scripts/test_rotated45.py --model "$MODEL" --mode rgb45 --record results/rotated45_rgb_dualview.mp4
    ;;

  stage1)
    RUN_NAME="${2:-v4_repro_g1}"
    echo "=== [Stage 1] 100% Pure Scratch (cur=0.25, 500k steps) -> runs/$RUN_NAME ==="
    python3 -u -m src.train \
      --run-name "$RUN_NAME" --algo sac --obs-mode dict --action-mode ee_delta \
      --steps 500000 --n-envs 8 --curriculum 0.25 --eval-curriculum 0.25 \
      --reverse-prob 0.40 --reverse-prob-end 0.00 --reverse-anneal-steps 300000 --reverse-mode mix \
      --train-duration 24.0 --eval-duration 30.0 --eval-freq 50000 --eval-episodes 10 \
      --gamma 0.99 --lr 3e-4 --batch-size 512 --buffer-size 600000 --grad-steps 8 --learning-starts 5000 \
      --floor-col-pen -0.25 --slide-weight -15.0 --seed 42
    ;;

  stage2)
    RESUME="${2:-runs/v4_repro_g1/best_model.zip}"
    RUN_NAME="${3:-v4_repro_g2}"
    echo "=== [Stage 2] Full Workspace Anti-Snatch (cur=1.0, 450k steps) from $RESUME -> runs/$RUN_NAME ==="
    python3 -u -m src.train \
      --run-name "$RUN_NAME" --algo sac --obs-mode dict --action-mode ee_delta \
      --resume "$RESUME" --steps 450000 --n-envs 8 --curriculum 1.0 --eval-curriculum 1.0 \
      --reverse-prob 0.0 --train-duration 24.0 --eval-duration 30.0 --eval-freq 50000 --eval-episodes 20 \
      --gamma 0.99 --lr 1.5e-4 --batch-size 512 --buffer-size 500000 --grad-steps 6 --learning-starts 10000 \
      --floor-col-pen -0.45 --slide-weight -120.0 --seed 102
    ;;

  stage3)
    RESUME="${2:-runs/v4_repro_g2/best_model.zip}"
    RUN_NAME="${3:-v4_repro_g3_dr}"
    echo "=== [Stage 3] Realistic Slow-Jetson DR + Physics DR (400k steps) from $RESUME -> runs/$RUN_NAME ==="
    python3 -u -m src.train \
      --run-name "$RUN_NAME" --algo sac --obs-mode dict --action-mode ee_delta \
      --resume "$RESUME" --steps 400000 --n-envs 8 --curriculum 1.0 --eval-curriculum 1.0 \
      --reverse-prob 0.0 --train-duration 24.0 --eval-duration 30.0 --eval-freq 50000 --eval-episodes 20 \
      --xy-noise 0.003 --obs-delay 1 --obs-delay-max 2 --cam-stride-max 2 \
      --parallax-scale 1.0 --occlusion-prob 0.10 --q-noise 0.003 --domain-rand \
      --gamma 0.99 --lr 1.0e-4 --batch-size 512 --buffer-size 500000 --grad-steps 6 --learning-starts 10000 \
      --floor-col-pen -0.50 --slide-weight -120.0 --seed 203
    ;;

  train_all)
    "$0" test
    "$0" stage1 v4_repro_g1
    "$0" stage2 runs/v4_repro_g1/best_model.zip v4_repro_g2
    "$0" stage3 runs/v4_repro_g2/best_model.zip v4_repro_g3_dr
    "$0" eval runs/v4_repro_g3_dr/best_model.zip
    "$0" export runs/v4_repro_g3_dr/best_model.zip exported_jetson_kit
    ;;

  export)
    MODEL="${2:-$DEFAULT_MODEL}"
    OUT_DIR="${3:-exported_jetson_kit}"
    echo "=== Exporting $MODEL -> complete Lab 410 Jetson Kit at $OUT_DIR ==="
    python3 -u -m src.export_jetson --model "$MODEL" --algo sac --action-mode ee_delta --out-dir "$OUT_DIR"
    python3 -u "$OUT_DIR/jetson_runner.py" --self-test
    ;;

  *)
    cat << 'USAGE'
Usage: ./scripts/run_v4_pipeline.sh <command> [args...]

Commands:
  test                                  Run Gate 0 pytest (10 tests) + Jetson kit self-test
  eval [model.zip]                      Audit Official Seed 0-9 RGB + Dev 20 Extreme Stress
  video [model.zip] [out.mp4]           Record Official Seed 0-9 unedited 1.0x dual-view MP4
  stress45 [model.zip]                  Run 54-case rotation grid + 12-case 45-deg RGB MP4
  stage1 [run_name]                     Train Stage 1 pure scratch (cur=0.25, 500k steps)
  stage2 [resume.zip] [run_name]        Train Stage 2 full workspace anti-snatch (cur=1.0, 450k)
  stage3 [resume.zip] [run_name]        Train Stage 3 Slow-Jetson DR + physics DR (400k)
  train_all                             Run Gate 0 -> Stage 1 -> Stage 2 -> Stage 3 -> Eval -> Export
  export [model.zip] [out_jetson_dir]   Export any trained model to a turnkey Lab 410 Jetson Kit
USAGE
    ;;
esac
