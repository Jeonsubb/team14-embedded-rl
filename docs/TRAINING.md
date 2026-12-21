# 학습 세부 사항: 정책 구조, 보상 함수, 학습·평가 명령

이 문서는 최종 정책의 바탕이 된 SAC 학습(처음부터 학습 → 실물 조건 이어 학습)의 세부 사항을 정리한다. 저장소 전체 개요와 최종 구성은 [README](../README.md)에 있다. 증류 단계(dst6_0 → dst16_c → hs_c)의 도구와 명령은 [`experiments/distill_tools/`](../experiments/distill_tools)에 있고, 재현 순서는 [REPRODUCE.md](REPRODUCE.md)에 정리했다.

## 비대칭 Actor-Critic 정책

`AsymmetricSACPolicy`는 Dict 관측 공간에서 Actor와 Critic이 서로 다른 키를 읽도록 분리한다.

- **Actor**는 `obs["actor"]`만 입력받는다. 이 벡터에는 실물(Jetson)에서도 얻을 수 있는 값만 들어간다: 관절 각도·속도, 정기구학으로 구한 말단 위치, 상단 카메라로 추정한 큐브 XY, 목표 기하 정보.
- **Critic**은 `obs["critic"]`을 입력받는다. Actor 관측에 시뮬레이터 내부 상태(접촉 정보 등)를 더한 벡터이며, 학습 중에만 사용한다.
- 두 네트워크는 특징 추출기를 공유하지 않는다(`share_features_extractor=False`). 실물에 배포할 때는 Actor만 내보낸다.

사용 예시는 다음과 같다. 환경의 관측 공간은 `"actor"`, `"critic"` 두 키를 가진 `gym.spaces.Dict`여야 한다.

```python
from stable_baselines3 import SAC
from src.asymmetric_policy import AsymmetricSACPolicy

model = SAC(
    AsymmetricSACPolicy,
    env,  # observation_space = Dict({"actor": Box(...), "critic": Box(...)})
    policy_kwargs={"net_arch": {"pi": [256, 256], "qf": [256, 256]}},
)
```

의존성: `torch`, `gymnasium>=1.0.0`, `stable-baselines3>=2.4.0`

## 보상 함수

증류 전 마지막 SAC 모델 `runs/v4_realft_zpp7/ckpt_150000.zip`(zpp7, 저장소의 `policy/zpp7.zip`과 같은 파일)을 학습할 때 쓴 보상이다. 이후의 증류 모델(dst6_0 → dst8_0 → dst16_c → hs_c)은 이 정책을 선생 데이터로 다듬은 것이라 보상을 새로 쓰지 않았다. 보상은 두 부분으로 나뉜다.

- **기본 보상:** `src/reward.py`의 `compute_reward()`가 계산한다.
- **실물 맞춤 추가 항:** 이어 학습 때 추가한 항이며, 학습 환경 `src/env.py`의 `step()` 안에서 환경 변수(`REALFT_*`)로 켠다.

`reward.py`는 `src/task_metrics.py`(성공 판정기)의 `GoalGeometry`, `PhysicalState`, `StepEvents`, `TaskMetrics`를 입력으로 받는다. 성공 판정기는 계획서대로 보상과 분리되어 있다.

### 기본 보상 (`compute_reward`)

길이 기준은 모두 큐브 크기(한 변 `L`, 반높이 `h`, 외접 반경 `r_c`)와 목표 반폭 `W_g`에서 계산한다. 고정 좌표나 임의로 정한 목표 높이는 쓰지 않는다.

| 항 | 값 | 조건 |
|---|---|---|
| `potential_delta` | `3.0 × (Φ_t − Φ_{t−1})` | 단계 퍼텐셜의 차이. Φ = 접근(최대 1.2) + 집기·들기(2.3) + 운반(3.0) + 내려놓기(1.8) + 놓기(1.7), 최대 10.0 |
| `hold_goal` | `(4.0 + 1.0·집게 열림 + 1.0·집게가 위로 빠짐) × 유지 진행 시간 − 0.15·행동²` | 목표 안에 놓고 2초를 채우는 동안. 유지 시간의 최고 기록이 늘어난 만큼만 준다 |
| `time_cost` | `−0.02` (놓은 뒤 유지가 늘지 않는 스텝은 `−0.05 − 0.15·행동²`) | 매 스텝 |
| `first_grasp`, `first_clean_grasp` | `+1.5`, `+3.0` | 회차마다 처음 한 번 |
| `first_lift`, `first_clear_lift` | `+2.5`, `+5.0` | 회차마다 처음 한 번 |
| `first_release` | `+5.0` | 회차마다 처음 한 번 |
| `success` | `+25.0` | 성공 판정 (밑면 전체가 목표 안, 집게 완전 해제, 2초 유지) |
| `success_center` | `+15 × clip(최소 여유 / (W_g − h), 0, 1)` | 성공했을 때. 최소 여유는 놓은 뒤 2초 동안 밑면과 목표 경계 사이의 최소 거리 (`REALFT_CENTER=15`) |
| `drop` | `−2.5` | 들어 올린 큐브를 떨어뜨림 |
| `premature_close` | `−0.45 × 접근 거리 게이트 × 집게 닫힘 정도` | 큐브에서 먼 곳에서 집게를 닫음 |
| `top_press` | `−1.5` | 들기 전에 큐브 윗면을 누름 |
| `floor_collision` | `−0.5` (`--floor-col-pen`) | 작업면과 충돌 |
| `action_cost`, `smoothness` | `−0.02 × 행동²`, `−0.05 × 행동 변화²` | 매 스텝 |
| `ungrasped_slide` | `−120 × 밀린 거리` (`--slide-weight`, 한쪽 턱만 닿으면 2배) | 집기 전에 큐브를 바닥에서 밀면 |

### 실물 맞춤 추가 항 (`env.py`, zpp7 학습 설정)

| 항 | 값 | 조건 (환경 변수) |
|---|---|---|
| `ee_high` | `−0.02 × (집게 높이 − 90 mm) / 1 cm` | 집게가 90 mm보다 높음 (`REALFT_ZPEN_W=0.02`) |
| `grip_squeeze` | `−0.1 × (조임 − 0.09 rad) / 0.05 rad` | 큐브를 쥔 동안 실제 턱과 명령의 차이가 0.09 rad를 넘음 (`REALFT_GRIPPEN_W=0.1`) |
| `reclose` | `−2 × 다시 닫힌 양 / 0.05 rad` | 목표 안에 내려놓은 뒤 집게를 다시 닫음 (`REALFT_RELPEN_W=2`) |
| `release_shift` | `−0.2 × 추가로 밀린 거리 / 1 mm` | 놓은 자리에서 3 mm를 넘게 밂 (`REALFT_RELSHIFT_W=0.2`) |
| `post_keep` | `+0.25` / 스텝 | 성공 뒤 12초 구간에서 큐브가 목표 안에 있고 로봇이 닿지 않음 (`REALFT_POST_S=12`) |
| `post_touch` | `−0.5` / 스텝 | 성공 뒤 구간에서 로봇이 큐브에 닿음 |
| `post_lost` | `−10`, 회차 종료 | 성공 뒤 구간에서 큐브가 목표를 벗어남 |

성공 뒤 12초 구간에서는 기본 보상 대신 `post_*` 세 항만 준다. 보상은 아니지만 함께 쓴 학습 조건은 다음과 같다.

- **행동 범위:** 집게 높이 명령 상한 90 mm(`EE_CMD_Z_MAX_M`), 쥔 동안 집게 조임 상한 0.09 rad(`GRIP_SQ_CAP_RAD`)
- **가장자리 처리:** 오른쪽 가장자리 큐브의 가상 회전(`VIRT_TARGET_Y`, `VIRT_MAX`)과, 학습 큐브의 25%를 가장자리에 배치(`SPAWN_Y_*`)
- **실물 조건:** 회차의 50%에만 켬(`REALFT_MIX_P=0.5`)
- **불러온 정책 유지:** actor를 불러온 정책에 붙잡는 BC 항(`BC_W=0.4`). 놓은 뒤에는 이 항을 끈다(`BC_RELEASED_FREE=1`)

학습 명령 (저장소 루트에서 실행, `scripts/run_realft.sh` 기본값은 `REALFT_PLAY=1 REALFT_OCC=1 REALFT_CENTER=15`):

```bash
env VIRT_TARGET_Y=-0.040 VIRT_MAX=0.045 SPAWN_Y_RANGE=-0.060,-0.045 SPAWN_Y_P=0.25 \
    GRIP_SQ_CAP_RAD=0.09 EE_CMD_Z_MAX_M=0.09 REALFT_ZPEN_W=0.02 REALFT_GRIPPEN_W=0.1 \
    REALFT_MIX_P=0.5 BC_W=0.4 WARMUP_WITH_POLICY=1 ACTOR_FREEZE_STEPS=20000 \
    REALFT_RELPEN_W=2 REALFT_RELSHIFT_W=0.2 \
    REALFT_POST_S=12 REALFT_POST_KEEP_W=0.25 REALFT_POST_LOST_PEN=10 REALFT_POST_TOUCH_W=0.5 \
    BC_RELEASED_FREE=1 EVAL_FREQ=25000 STEPS=150000 SEED=751 \
    RUN=v4_realft_zpp7 RESUME=runs/v4_realft_zpr1/ckpt_150000.zip ./scripts/run_realft.sh
```

이어 학습 순서는 `v4_pos_g3b_cur` 400k → `mix1` 200k → `zpg` 150k → `zph` 150k → `zpr1` 150k → `zpp7` 150k이다. 앞 단계에서는 위 항 중 일부만 켰다. 놓기 감점(`reclose`, `release_shift`)은 `zpr1`부터, 성공 뒤 구간 항은 `zpp7`에서만 켰다.

## 학습과 평가 실행

모든 명령은 저장소 루트에서 실행한다. 셸 스크립트는 `PY` 환경 변수로 파이썬을 고를 수 있고, 지정하지 않으면 현재 활성화된 가상환경의 `python`을 쓴다.

```bash
pip install -r requirements-train.txt     # PyTorch는 먼저 따로 설치
python -m pytest -q tests/test_env.py     # 단위 테스트 (10개)
```

**학습:** `run_pos_roll_scratch.sh`가 1~3단계(`v4_pos_g1` → `g2` → `g3`)를 처음부터 학습한다. 3단계 이후의 도메인 무작위화 커리큘럼은 `run_3b_dr_curriculum.sh`, 실물 맞춤 이어 학습은 위 `run_realft.sh` 명령으로 진행한다. `run_v4_pipeline.sh`의 기본 모델 경로 `pretrained/v4/...`는 음수 손목 분기 모델이라 저장소에 넣지 않았다. 이 스크립트는 모델 경로를 인자로 넘겨서 쓴다.

**시뮬레이션 평가:**

```bash
python -m src.evaluate --model runs/v4_realft_zpp7/ckpt_150000.zip --suite submission \
    --out eval/my_eval.json --record my_eval.mp4
```

**Jetson 키트로 내보내기:** `jetson_kit/`를 틀로 복사한 뒤 새 Actor 가중치와 `config/`, `kinematics.py`, `vision.py`를 덮어쓴다.

```bash
python -m src.export_jetson --model runs/v4_realft_zpp7/ckpt_150000.zip --out-dir /tmp/my_kit
```

**실물 실행기 검증 (`tools/`):**

- `tools/fake_ros_sim.py`: Jetson 실행기 `jetson_kit/jetson_runner.py`의 `run_ros2_live()`를 그대로 실행한다. ROS2, 카메라, YOLO, 시간만 가짜로 바꾸고 MuJoCo 로봇을 실물처럼 구동한다. 접힌 자세에서 시작해 `[OBSERVE]`부터 `[RETURN]`까지 실물과 같은 순서로 돌고, 끝에 큐브가 목표 안에 있는지 출력한다.
  ```bash
  YOLO_FAKE=1 python tools/fake_ros_sim.py jetson_kit 0 -1.70 1.50 1.30 30   # <키트> <시드> <lift elbow wrist_flex 접힘 각도> <초>
  ```
- `tools/fold_batch.sh`, `tools/edge_batch.sh`: 위 검증을 시드 0~9, 그리고 시작 구역 가장자리 12곳에 대해 병렬로 돌리고 성공 수를 센다 (`tools/fold_batch.sh <태그> jetson_kit`).
- `tools/eval_final.py`: 실물 채점처럼 끝 상태로 성공을 판정한다. 실행기가 성공 정지했을 때(A)와 정지 없이 30초를 채웠을 때(B)를 따로 센다.
  ```bash
  REALFT_POST_S=30 python tools/eval_final.py . runs/v4_realft_zpp7/ckpt_150000.zip 0-9 1   # <저장소> <모델> <시드 범위> <DR 여부>
  ```
