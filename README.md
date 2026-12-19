# 14조 임베디드 시스템 텀프로젝트: Advanced Pick-and-place

박태훈 · 정서영 · 전동훈

MuJoCo 시뮬레이터에서 무작위 위치에 놓인 25 mm 큐브 하나를 집어 들어 올린 뒤, 목표 영역(중심 (0.390, 0.000) m, 50 × 50 mm)까지 운반하여 내려놓는 정책을 강화학습으로 학습한다. 학습한 정책은 수업용 SO-101 실물 로봇에 적용하고, 시뮬레이션과 실물에서 같은 성공 조건으로 평가한다. 검사일은 2026-12-21(월)이다.

## 현재 저장소 내용

`main`에는 현재 실물 후보 모델(v11 키트, zpp7 150k)을 학습하고 평가하고 Jetson에 배포하는 데 쓴 코드 전체가 있다. 2026-12-10에 `donghun` 브랜치에서 병합했다. 각자 브랜치에서 개선한 내용은 PR로 `main`에 병합한다. Jetson 키트는 `donghun` 브랜치에서 먼저 갱신하므로, Jetson에서는 `JETSON_GUIDE.md`대로 `donghun` 브랜치를 clone한다. `src/`는 팀 키트(`emb_tp_v4_team_kit`)에 실물 맞춤 이어 학습용 수정을 더한 버전이다. 팀 키트와 다른 파일은 `env.py`, `reward.py`, `train.py`, `kinematics.py`이고, 나머지는 같다.

| 경로 | 설명 |
|---|---|
| `src/env.py` | MuJoCo 학습 환경 `PickPlaceEnv`. Actor 48D·Critic 62D Dict 관측, `ee_delta` 행동, 도메인 무작위화, 실물 맞춤 항(`REALFT_*` 환경 변수) |
| `src/reward.py` | 보상 함수. 아래 "보상 함수" 참고 |
| `src/task_metrics.py` | 성공 판정기 (`GoalGeometry`, `PhysicalState`, `StepEvents`, `TaskMetrics`). 보상과 분리되어 있다 |
| `src/kinematics.py` | SO-101 정기구학·역기구학 (`ArmKinematics`). `CLAMP_IK=1`일 때만 관절 한계 처리가 추가되고, 기본 동작은 키트와 같다 |
| `src/asymmetric_policy.py` | SB3 SAC용 비대칭 Actor-Critic 정책 (`AsymmetricSACPolicy`) |
| `src/vision.py` | 카메라 투영, 호모그래피, OpenCV·YOLO 큐브 검출기 |
| `src/train.py` | 학습 진입점 (`python -m src.train`). 이어 학습(`--resume`)과 불러온 정책을 붙잡는 BC 항(`BC_W`) 포함 |
| `src/evaluate.py` | 시드별 평가, json 결과와 MP4 영상 기록 |
| `src/export_jetson.py` | SAC 모델의 Actor를 NumPy 가중치(`actor_weights.npz`)로 내보내 Jetson 키트를 만든다 |
| `config/` | `control.yaml`(관절 한계, 준비 자세, 실물 보정값), `task.yaml`(큐브·목표·시작 구역, 성공 판정 기준) |
| `models/` | MuJoCo 장면(`pick_place_scene.xml`), 로봇 XML, SO-101 메시(STL) |
| `scripts/` | 학습 스크립트. `run_realft.sh`(실물 맞춤 이어 학습), `run_pos_roll_scratch.sh`(양수 손목 분기 1~3단계 처음부터), `run_stage3_gradual.sh`, `run_3b_dr_curriculum.sh`, `run_v4_pipeline.sh`, 진단용 `diagnose_quality.py`, `test_rotated45.py`, `convert_for_numpy1.py` |
| `tests/test_env.py` | FK/IK, 성공 판정, 비대칭 정책, Jetson 내보내기 단위 테스트 |
| `tools/` | 실물 실행기 검증 도구. 아래 "학습과 평가 실행" 참고 |
| `eval/` | 공식 시드 0~9 평가 결과 json (`v10_zpp7_150k`: 10/10, `v8_zph150k`: 10/10) |
| `jetson_kit/` | 준비 자세 시작 Jetson 키트 (현재 v17, 실물 미시험). 정책은 접힌 자세에서 고정 경로로 편 뒤(`[UNFOLD]`) 시작한다. 실행 방법은 `jetson_kit/JETSON_GUIDE.md` |
| `jetson_kit_fold/` | 접힌 자세 시작 Jetson 키트 (현재 fold7, 실물 미시험, 실물 주력 후보). `[UNFOLD]` 없이 정책이 접힌 자세에서 직접 팔을 편다. 실행 방법은 `jetson_kit_fold/JETSON_GUIDE.md` |

두 키트의 정책 가중치는 같다. zpp7 150k를 증류한 `dst8_0`이며, 증류에 쓴 도구는 아직 이 저장소에 없다. 실행기도 같은 패치(`--loop-dt hybrid`)를 쓴다. `--loop-dt fixed`를 붙이면 이전 키트(v16, fold6)와 똑같이 동작한다. 관절 영점 `config/joints.yaml`과 서보 노드는 v11과 같다.

체크포인트(`runs/`)와 영상(`*.mp4`)은 용량 때문에 올리지 않았다. 아래 명령에 나오는 `runs/...` 경로는 학습을 돌리면 저장소 안에 생긴다.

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

현재 실물 모델 `runs/v4_realft_zpp7/ckpt_150000.zip`을 학습할 때 쓴 보상이다. 보상은 두 부분으로 나뉜다.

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

## 역할 분담

`Team14_Embedded_RL_Project_Plan.pdf` 7장에 정한 역할을 따른다. "관련 코드" 열은 팀 키트(`emb_tp_v4_team_kit`)의 파일 구성을 기준으로 각 역할에 해당하는 파일을 정리한 것이며, 작업하면서 바뀔 수 있다.

| 팀원 | 담당 업무 및 산출물 | 관련 코드 (팀 키트 기준) | 브랜치 |
|---|---|---|---|
| 박태훈 | MuJoCo 환경 구축, 역기구학 및 시뮬레이션·실물 로봇 제어기 구현 | `models/`, `src/kinematics.py`, `config/control.yaml`, `jetson_kit/arm_io_node.py`, `jetson_kit/hardware_interface.py` | `taehoon` |
| 정서영 | PPO 학습 환경 구축, 관측·행동 공간 구현, 모델 학습 및 성능 최적화 | `src/env.py`, `src/asymmetric_policy.py`, `src/train.py`, `src/evaluate.py` | `seoyoung` |
| 전동훈 | 큐브 위치·자세 인식, 카메라 좌표 보정, 시뮬레이션과 실물의 관측값 연동 | `src/vision.py`, `jetson_kit/camera_io.py`, `jetson_kit/calibrate_*.py`, `jetson_kit/jetson_runner.py`의 `build_obs()` | `donghun` |
| 공동 수행 | 보상 설계, 실물 정책 통합, 비교실험, 문제 해결 및 결과 분석 | `src/reward.py`, `src/task_metrics.py`, `config/task.yaml` | `main`에 PR로 병합 |

## 일정

| 기간 | 수행 내용 | 완료 목표 |
|---|---|---|
| 1주차 (12/03~12/09) | MuJoCo 모델, 좌표계, 제어기 확인 및 reset/step과 성공 판정 구현. 학습 환경 구축 및 기본 보상 실험 | 환경 코드, 초기 정책, 성공·실패 로그 |
| 2주차 (12/10~12/16) | 단계별 보상 적용 및 기본·개선 정책 비교. 마찰, 큐브 질량, 센서 오차 등의 무작위화 검토, 실제 로봇 좌표 보정 | 학습곡선, 비교 결과, 실물 관측·제어 연결 |
| 3주차 (12/17~12/21) | 실물 적용 및 제어 오류 개선. 최종 정책·설정 고정, 시뮬레이션 10회 시험 영상 촬영, 보고서·소스코드 및 검사 준비 | 최종 모델, 영상, 소스코드 및 보고서 |

## 협업 방식

1. 각자 자기 이름의 브랜치(`taehoon`, `seoyoung`, `donghun`)에서 작업하고 자주 push한다.
   ```bash
   git clone https://github.com/Jeonsubb/team14-embedded-rl.git
   cd team14-embedded-rl
   git switch -c <내 브랜치>
   git push -u origin <내 브랜치>
   ```
2. `main`에는 직접 push하지 않는다. 다른 팀원이 쓸 수 있는 상태가 되면 Pull Request를 열고, 한 명 이상이 확인한 뒤 병합한다.
3. 학습을 돌린 커밋이나 PR에는 실행 설정(명령어, 학습 스텝, 시드), 결과(성공률, 실패 유형), 바꾼 이유를 함께 적는다. 계획서 8장에 따라 문제 원인, 수정 시도, 전후 결과를 매주 남기기 위해서이다.
4. 모델 가중치(`*.zip`, `*.pt`, `*.npz`), 학습 로그(`runs/`), 영상(`*.mp4`)은 용량이 커서 git에 올리지 않는다. 파일은 공유 드라이브에 올리고, 커밋 메시지나 PR에 파일 이름과 위치를 적는다. 단, Jetson에서 clone해서 바로 실행하는 `jetson_kit/models/`의 가중치(`actor_weights.npz`, `vision_pose_best.pt`)는 예외로 git에 올린다.

## 반드시 지킬 과제 규정

- Actor 입력에는 실물에서 얻을 수 있는 값만 넣는다. 시뮬레이터 내부 상태는 Critic과 보상에만 쓴다.
- 접근부터 해제까지 모든 동작을 정책 신경망 하나가 결정한다. 규칙 기반 동작을 섞지 않는다.
- 보상 함수에 고정 좌표나 임의로 정한 최적값 상수를 넣지 않는다.
- 공식 평가 시드 `0~9`는 최종 검증에만 쓴다. 학습, 튜닝, 모델 선택에는 개발용 시드(`10000+`, `20000+`)만 쓴다.
- 실물 `wrist_roll`은 `[+0.04, +2.91] rad` 범위만 안전하다. 음수 값을 명령하면 손목이 180° 돌면서 카메라 선이 감긴다. 실물에 올릴 모델과 설정은 손목 회전이 양수 구간인지 먼저 확인한다.
