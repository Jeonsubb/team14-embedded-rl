# SO-101 Advanced Single-Cube Pick-and-Place — V4 팀 학습·검증·배포 키트 (WSL/Linux 전용)

> 이 키트 하나로 **WSL2 / Ubuntu Linux 환경에서 V4 전체 검증 → 영상 녹화 → 처음부터(또는 중간 단계부터) 재학습·개선 → Lab 410 Jetson 실기 키트 원클릭 생성**까지 모든 과정을 그대로 재현할 수 있습니다.
>
> 실물 로봇팔이 연결된 **Lab 410 Jetson 실행 방법**은 이 키트 안의 [`jetson_kit/JETSON_GUIDE.md`](jetson_kit/JETSON_GUIDE.md)를 그대로 따라 하시면 됩니다.

---

## 1. V4 핵심 성과 요약 (100% 순수 Scratch · 임의 최적값 상수 0개)

| 평가 항목 | V4 최종 모델 (`pretrained/v4/stage3_dr_best.zip`) |
|---|---|
| **공식 `Seed 0~9` 실제 렌더링 `top_view` RGB** | **`10/10 (100.0%)`**, `flr = 0`, `drops = 0`, 평균 드래그 **`10.7 mm` (`max 14.7 mm`)**, `maxZ = 38.0 mm`, `t = 8.30 s`, 목표 안착 마진 `6.1~11.3 mm` |
| **Dev 20시드 실제 렌더링 `top_view` RGB** | **`20/20 (100.0%)`**, `flr = 0`, `drops = 0`, 평균 드래그 `13.8 mm`, `maxZ = 38.4 mm` |
| **Dev 20시드 극한 Slow-Jetson 스트레스** (`10 Hz + 150 ms + 4 mm + 0.004 rad`) | **`20/20 (100.0%)`**, `flr = 0.05/ep`, 평균 드래그 `17.7 mm`, `maxZ = 41.2 mm` |
| **9개 극단 위치 × `±45°` 실제 RGB** | **`12/12 (100.0%)`** (11/12 무드롭·무충돌) |
| **54건 극단 위치×각도(`0°~±45°`) 전수 격자** | **`52/54 (96.3%)`** (`X=270~300 mm` 전 구간 `36/36 = 100%`) |
| **Jetson 48D 순수 NumPy 추론** | `PyTorch vs NumPy max_diff = 1.39e-6`, `~0.6 ms/step`, `numpy==1.26.4` 호환 |

---

## 2. 폴더 구조 한눈에 보기

```text
emb_tp_v4_team_kit/
├── README.md                        # 현재 문서 (WSL/Linux 학습·실험·평가 가이드)
├── requirements-train.txt           # 학습·평가·영상녹화 의존성
├── config/
│   ├── control.yaml                 # [수정 포인트] 서보 속도([0.20..0.48]), 안전 관절각 한계, IK 범위
│   └── task.yaml                    # 공식 과제 계약 (스폰/목표 영역, 30s, 2s 유지)
├── models/                          # 공식 MuJoCo XML + STL (Lectures/week13.zip SHA-256 일치)
├── src/
│   ├── kinematics.py                # 5-DOF 해석적 IK + 공식 robot.xml 6관절 죠 패드 FK (0.00 um)
│   ├── task_metrics.py              # 공식 성공 판정·반치팅·드래그·단조 홀드(max_hold_elapsed)
│   ├── reward.py                    # [수정 포인트] 임의 최적값 상수 0개 보편적 보상함수
│   ├── env.py                       # [수정 포인트] 48D Actor / 62D Critic + 접촉 법선 top_press + Slow-Jetson DR
│   ├── asymmetric_policy.py         # Actor(48D) / Critic(62D) 완전 격리 비대칭 SAC 정책
│   ├── vision.py                    # 카메라 투영, 호모그래피, OpenCV / YOLO-Hybrid 검출기
│   ├── train.py                     # WSL/Linux 병렬 SAC 학습기 (SubprocVecEnv fork)
│   ├── evaluate.py                  # 공식 Seed 0~9 / Dev 평가 + 무편집 1.0x 듀얼뷰 MP4 녹화
│   └── export_jetson.py             # 새 모델 -> 완성형 Lab 410 Jetson 키트 원클릭 변환
├── scripts/
│   ├── diagnose_quality.py          # 시드별 정밀 품질 감사 (cLocZ, preG/G2L, maxZ, flr, drp, mgn)
│   ├── test_rotated45.py            # 54건 극단 격자 & 12건 45° 집중 RGB 영상 녹화
│   └── run_v4_pipeline.sh           # 원클릭 실행 스크립트
├── tests/test_env.py                # Gate 0 단위 테스트 10종
├── pretrained/v4/
│   ├── stage1_g1_best.zip           # Stage 1 순수 Scratch (cur=0.25, 500k)
│   ├── stage2_g2_best.zip           # Stage 2 전체영역 정지파지 (cur=1.0, 450k)
│   ├── stage3_dr_best.zip           # ★ V4 최종 모델 (Slow-Jetson DR 400k)
│   └── logs/                        # 단계별 학습 로그 & 공식 Seed 0~9 평가 JSON
└── jetson_kit/                      # ★ Lab 410 Jetson 즉시 배포용 완성본 (JETSON_GUIDE.md 포함)
```

---

## 3. WSL2 / Ubuntu 환경 설치 (최초 1회, 5분)

```bash
# 1. 압축 해제 및 이동
cd ~
unzip -o emb_tp_v4_team_kit.zip
cd ~/emb_tp_v4_team_kit
chmod +x scripts/run_v4_pipeline.sh

# 2. Python 가상환경 생성 및 활성화 (Python 3.10 ~ 3.12 권장)
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip

# 3. PyTorch CUDA 설치 (NVIDIA GPU가 있는 경우 — CUDA 12.x 예시)
python3 -m pip install torch --index-url https://download.pytorch.org/whl/cu124
# (GPU가 없으면 일반 CPU 버전: python3 -m pip install torch)

# 4. 나머지 학습·시뮬레이션·영상 녹화 패키지 설치
python3 -m pip install -r requirements-train.txt

# 5. CUDA 및 MuJoCo 설치 확인
python3 -c "import torch, mujoco, stable_baselines3, cv2, imageio; print('CUDA:', torch.cuda.is_available(), '| MuJoCo:', mujoco.__version__)"
```

> **헤드리스(모니터 없는) WSL/Linux에서 RGB 렌더링 오류가 날 경우**:
> ```bash
> export MUJOCO_GL=egl   # 또는 osmesa
> ```

---

## 4. 5분 빠른 체험 — 검증 · 품질 감사 · 영상 뽑기

새 터미널에서는 항상 먼저 가상환경을 활성화하세요:
```bash
cd ~/emb_tp_v4_team_kit
source .venv/bin/activate
```

### 4-1. Gate 0 단위 테스트 (10종) + Jetson 자가 점검 (약 5초)
```bash
./scripts/run_v4_pipeline.sh test
```
- `10 passed` 및 `Jetson offline self-test OK | obs_dim=48`이 출력되면 환경 준비 완료!

### 4-2. 동봉된 V4 최종 모델 정밀 감사 (공식 `Seed 0~9` RGB + 극한 스트레스 20시드)
```bash
./scripts/run_v4_pipeline.sh eval
```
- 시드별 `maxZ`, `drag (preG / G2L)`, 첫 접촉 깊이 `cLocZ`, `flr`, `drp`, 목표 마진 `mgn`이 표로 출력됩니다.

### 4-3. 공식 `Seed 0~9` 무편집 1.0x 듀얼뷰 MP4 영상 뽑기
```bash
./scripts/run_v4_pipeline.sh video
```
- `results/official_seed0_9_rgb_dualview.mp4`와 `results/official_seed0_9_rgb_dualview.json`이 생성됩니다.

### 4-4. 54건 극단 위치×각도 격자 + 12건 45° 집중 RGB 듀얼뷰 영상 뽑기
```bash
./scripts/run_v4_pipeline.sh stress45
```
- 9개 극단 위치 × 6개 상대각(`0°, 22.5°, ±40°, ±45°`) 54건 표 출력 후, `results/rotated45_rgb_dualview.mp4`가 생성됩니다.

---

## 5. V4 3단계 순수 Scratch 학습 재현하기

V4는 **기존 가중치·시연 없이 100% 순수 Scratch**로 아래 3단계 커리큘럼을 거쳐 학습했습니다.
*(RTX 4070 SUPER 기준 전체 약 1.8시간 소요: Stage 1 ~50분, Stage 2 ~40분, Stage 3 ~35분)*

### 방법 A — 전체 3단계 한 번에 돌리기
```bash
./scripts/run_v4_pipeline.sh train_all
```

### 방법 B — 단계별로 확인하며 돌리기 (권장)
```bash
# [Stage 1] 100% 순수 Scratch, 중앙 영역(cur=0.25), 500k steps
# 통과 기준: SR >= 9/10, flr ≈ 0, maxZ >= 25mm, cLocZ ~ -103mm (윗면 누름 0건)
./scripts/run_v4_pipeline.sh stage1 my_v4_g1

# [Stage 2] 전체 영역(cur=1.0) + 강한 반낚아채기(slide=-120, 단면 2배 -240), 450k steps
# 통과 기준: Dev 20시드 >= 19/20, mean_drag <= 15mm, flr ≈ 0, drp = 0
./scripts/run_v4_pipeline.sh stage2 runs/my_v4_g1/best_model.zip my_v4_g2

# [Stage 3] 현실적 Slow-Jetson DR (3mm + 50~100ms + 10~20Hz + 시차 + 10% 가림 + q=0.003 + 물리 DR), 400k steps
# 통과 기준: Dev 20 RGB >= 19/20, 극한 스트레스 >= 19/20
./scripts/run_v4_pipeline.sh stage3 runs/my_v4_g2/best_model.zip my_v4_g3_dr
```

### 방법 C — 동봉된 Stage 1 / Stage 2 체크포인트에서 바로 이어서 빠르게 개선 실험하기!
처음 50분(Stage 1)을 아끼고 **반낚아채기 강도나 DR 조건만 빠르게 실험**하고 싶다면:
```bash
# Stage 1 완료 모델에서 바로 Stage 2 실험 시작:
./scripts/run_v4_pipeline.sh stage2 pretrained/v4/stage1_g1_best.zip exp_stage2

# Stage 2 완료 모델에서 바로 DR 조건만 바꿔 Stage 3 실험 시작:
./scripts/run_v4_pipeline.sh stage3 pretrained/v4/stage2_g2_best.zip exp_stage3_dr
```

---

## 6. 팀원 개선·실험 가이드 & 절대 준수 과제 규정

### 주요 수정 포인트
- **로봇 속도·안전 관절각·작업공간**: `config/control.yaml` (`max_velocity_rad_s`, `joint_low_rad/high_rad`, `ee_ws_low`)
- **보상함수(파지·리프트·미끄럼·홀드)**: `src/reward.py` (수정 후 반드시 `pytest tests/test_env.py` 실행!)
- **관측 공간 / DR 강도**: `src/env.py` (Actor 관측 차원을 바꾸면 `jetson_kit/jetson_runner.py`의 `build_obs()`도 동일하게 맞춰야 함!)
- **학습 중 진단**: 학습이 도는 동안에도 다른 터미널에서 최신 체크포인트를 바로 감사할 수 있습니다:
  ```bash
  python3 scripts/diagnose_quality.py runs/<실행이름>/best_model.zip --start-seed 10000 --n 20 --cur 1.0
  ```

### ⚠️ 절대 깨면 안 되는 과제 필수 규정 5가지 (`ADVANCED_TASK_NOTES.md`)
1. **학습(WSL/PC)과 실행(Jetson) 분리**: Actor 입력에는 오직 Jetson 실기 센서(관절각·속도, FK, 상단 카메라 2D XY, 목표 기하)만 사용 (시뮬레이터 특권 상태는 Critic 전용).
2. **행동 출력**: `ee_delta` (EE pose → IK) 또는 `joint_delta`만 유효.
3. **휴리스틱·룰 기반 동작 0%**: 접근·파지·들기·이송·안착·릴리즈 전 과정을 단일 RL 신경망이 결정.
4. **보상함수에 고정 좌표·임의 최적값 상수 금지**: 월드 좌표·관절각 타겟·임의 `mm/rad` 목표 높이를 넣지 말고, `GoalGeometry`, 큐브 크기 `L/h/r_c`, 6관절 죠 FK, 물리 접촉 법선, `task.yaml` 공식 계약에서만 연산.
5. **공식 `Seed 0~9` 격리**: 학습·튜닝·모델 선택에는 Dev 시드(`10000+`, `20000+`)만 사용하고, 공식 `Seed 0~9`는 최종 검증에만 사용.

---

## 7. 새로 학습한 모델 → 완성형 Lab 410 Jetson 키트 원클릭 생성!

개선된 모델(`runs/<실행이름>/best_model.zip`)이 완성되면 아래 **명령 1줄**로 **Lab 410 Jetson에 바로 복사해 실행할 수 있는 완성형 키트**를 생성합니다:

```bash
./scripts/run_v4_pipeline.sh export runs/<실행이름>/best_model.zip my_new_jetson_kit
```

- `my_new_jetson_kit/` 안에는 `arm_io_node.py`, `camera_io.py`, `check_jetson_env.py`, `test_camera_and_detector.py`, `calibrate_arm_camera.py`, `jetson_runner.py`, `JETSON_GUIDE.md`, `vision_pose_best.pt`와 방금 학습한 최신 `models/actor_weights.npz`가 모두 자동으로 패키징됩니다.
- 동시에 **`PyTorch vs NumPy max_diff < 1e-5` 일치 검증** 및 **`--self-test`**까지 자동으로 통과 확인됩니다!
- 이제 `zip -r my_new_jetson_kit.zip my_new_jetson_kit`으로 압축해 Jetson으로 옮긴 뒤 **`JETSON_GUIDE.md`**를 그대로 따라 실행하시면 됩니다.
