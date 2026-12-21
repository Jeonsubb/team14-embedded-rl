# 재현 방법

시뮬레이션 평가, 실물 실행, 학습을 처음부터 다시 하는 방법을 정리한다. 저장소 개요는 [README](../README.md), 보상과 SAC 학습 명령의 세부 사항은 [TRAINING.md](TRAINING.md)에 있다.

## 1. 환경

제출 결과를 만든 환경은 다음과 같다.

| 패키지 | 버전 |
|---|---|
| Python | 3.12.14 |
| mujoco | 3.11.0 |
| numpy | 1.26.4 |
| stable-baselines3 | 2.9.2 |
| gymnasium | 1.3.0 |
| torch | 2.9.1 (CPU 버전으로 충분하다) |

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install torch
pip install -r requirements-train.txt     # PyYAML, opencv-python, imageio, imageio-ffmpeg 등
```

Jetson 실물 실행에는 PyTorch가 필요 없다. Actor를 NumPy로 계산하기 때문이다. Jetson 쪽 설치는 [`jetson_kit_fold9/JETSON_GUIDE.md`](../jetson_kit_fold9/JETSON_GUIDE.md)를 따른다.

## 2. 시뮬레이션 평가 (공식 Seed 0~9, 접힌 자세 시작)

저장소 최상위에서 실행한다. 최종 정책 `policy/hs_c.zip`이 저장소에 들어 있으므로 clone한 뒤 바로 돌릴 수 있다.

```bash
bash sim_fold/eval_final.sh policy/hs_c.zip eval/my_eval.json my_eval.mp4
```

- 결과는 10회 중 9회 성공이다. 회차별 수치는 [`eval/final_hs_c_fold_seed0_9.json`](../eval/final_hs_c_fold_seed0_9.json), 제출 영상과 같다.
- Seed 8(왼쪽 끝, yaw −65°)은 큐브를 들지 못하고 30초를 넘긴다.
- 영상에는 회차 번호, Seed, 시뮬레이션 경과 시간, 마지막 결과표가 들어간다. 세 번째 인자(영상 경로)를 빼면 영상을 만들지 않아 금방 끝난다(노트북 CPU에서 약 7초).
- 스크립트가 설정하는 환경 변수와 그 의미는 [`sim_fold/eval_final.sh`](../sim_fold/eval_final.sh) 주석에 있다.

비교용 fold8은 다음과 같이 실행한다.

```bash
bash sim_fold/eval_final.sh policy/dst16_c.zip eval/fold8.json
```

### 실행기 검증 하네스

`tools/fake_ros_sim.py`는 실물 실행기 `jetson_runner.py`의 코드를 고치지 않고 MuJoCo 위에서 그대로 돌리는 하네스이다. ROS, 카메라, 시계를 가짜로 바꿔 시뮬레이션 로봇을 실물처럼 움직이며, 관절 영점 차이(`TRUE_BIAS`)와 큐브 시작 위치(`CUBE_PLACE`)를 바꿔 가며 시험할 수 있다. 묶음 실행은 `tools/fold_batch.sh`와 `tools/edge_batch.sh`가 맡고, 실물 채점처럼 끝 상태로 판정하는 평가는 `tools/eval_final.py`가 맡는다. 사용법은 [TRAINING.md](TRAINING.md)의 "학습과 평가 실행" 절에 있다.

## 3. 실물 실행 (Jetson, Lab 410)

[`jetson_kit_fold9/JETSON_GUIDE.md`](../jetson_kit_fold9/JETSON_GUIDE.md) 맨 위 "검사용 최종 실행"의 순서를 따른다. 서보 노드를 켜고 토크를 켠 뒤, 모든 회차를 아래 명령 그대로 실행한다.

```bash
cd team14-embedded-rl/jetson_kit_fold9
python3 jetson_runner.py --mode ros2 --camera csi --hsv-config config/hsv_active.yaml \
    --homography homography.json --show
```

팔을 접은 자세에서 시작하면 YOLO가 큐브를 찾고, 정책이 팔을 펴서 큐브를 옮긴 뒤 접힌 자세로 돌아온다. 2026-12-20 Lab 410 실물에서 47회 중 42회 성공했다.

## 4. 학습 재현

| 단계 | 결과 모델 | 방법 |
|---|---|---|
| 1. SAC 처음부터 학습 | g1 → g2 → g3 → g3b_cur | `scripts/run_pos_roll_scratch.sh`(g1 → g2 → g3), 이어서 `scripts/run_3b_dr_curriculum.sh` |
| 2. 실물 조건 이어 학습 | mix1 → zpg → zph → zpr1 → zpp7 | [TRAINING.md](TRAINING.md)의 `run_realft.sh` 명령 |
| 3. 증류 1~3차 | dst6_0 → dst7_3 → dst8_0 (fold7) | `experiments/distill_tools/distill_train.py`. 선생 규칙 `edge_expert.py`, 선생 기록 `rec_t7.sh`·`rec_t8.sh`, 증류 실행 `dst7.sh`·`dst8.sh` |
| 4. 준비 자세 경유 증류 | dst16_c (fold8) | `experiments/distill_tools/v19_viaready/` |
| 5. 놓기 위치 증류 | hs_c (fold9, 최종) | `experiments/distill_tools/v20_hold_shift/fold10.sh` |

**4단계 (dst8_0 → dst16_c).** `rec_vr.sh`로 두 종류의 기록을 만든다. 하나는 선생 기록(접힌 자세 → 관절 보간으로 준비 자세 → dst8_0)이고, 다른 하나는 준비 자세에서 시작한 dst8_0 기록이다. 그다음 아래 명령으로 증류한다.

```bash
STEPS=40000 LR=2e-4 BS=4096 zsh dst10.sh dst16_c 0
```

**5단계 (dst16_c → hs_c).** 선생은 dst16_c이고, 큐브를 쥔 동안(두 턱 접촉 0.25초 이상)만 큐브 관측을 팬 축에서 큐브 방향으로 4.5 mm 옮겨 본다(`goal_tf.py`의 `radial_shift`, `eval_map.py`의 `HOLD_SHIFT_M`). 선생 기록 7묶음(접힌 자세 시작 6묶음과 준비 자세 시작 1묶음, 시드 400000~460000)으로 dst16_c에서 2만 스텝 증류했다. 학습률은 1e-4, 배치는 2048, 학습 시드는 3이다(`distill_train_vr.py`, `HS_R=0.0045`).

**Jetson 가중치 만들기.** 증류한 SB3 모델의 Actor를 `experiments/distill_tools/v20_hold_shift/export_npz.py`로 NumPy 가중치(`actor_weights.npz`)로 내보내고, `apply_kit.sh`로 키트의 `models/`에 넣었다. 준비 자세 시작 키트를 처음부터 새로 만드는 도구는 `src/export_jetson.py`이다.

### 주의할 점

- 증류의 선생이나 시작점으로 쓴 모델(zpp7, dst6_0, dst7_3, dst8_0, dst16_c)은 [`policy/`](../policy)에 있다.
- `experiments/` 아래 스크립트는 작업할 때 `/tmp/pp_diag`, `/tmp/pp_scripts`, `/tmp/rl_ana`, `/tmp/hs` 같은 작업 폴더와 노트북의 절대 경로를 그대로 썼다. 다시 돌리려면 경로를 바꿔야 한다.
- 학습 로그(`runs/`)와 중간 체크포인트는 용량 때문에 저장소에 넣지 않았다.
