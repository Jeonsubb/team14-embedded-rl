# 14조 Advanced Pick-and-place

**003분반 14조 · 박태훈 · 정서영 · 전동훈** · 임베디드시스템설계및실험 텀프로젝트 (2026-12)

SAC로 학습한 정책 하나가 접힌 자세에서 팔을 펴는 동작부터 큐브를 집어 50 mm 목표 영역에 내려놓기까지 모든 관절 명령을 결정한다. MuJoCo 시뮬레이션에서 학습하고, 같은 정책을 Lab 410의 SO-101 실물 로봇(Jetson)에서 실행한다.

![시뮬레이션 공식 Seed 0: 접힌 자세에서 출발한 최종 정책이 큐브를 들어 목표로 옮기는 장면](docs/images/sim_seed0_carry.png)

<sub>시뮬레이션 공식 Seed 0, 10.45초: 최종 정책(hs_c)이 큐브를 37.6 mm 들어 목표로 운반하는 장면 (왼쪽 위 카메라 시점, 오른쪽 옆 시점)</sub>

## 결과

| 평가 | 조건 | 결과 |
|---|---|---|
| 시뮬레이션 공식 Seed 0~9 | 실물과 같은 접힌 자세 시작, 제출 영상 | **9/10** (성공 회차 평균 16.0초) |
| 시뮬레이션 확장 평가 | 시작 구역 격자 420 + 무작위 200 + 구석 120 + 45° 고정 280회 | **948/1020** (92.9%) |
| 실물 Lab 410 (2026-12-20) | 최종 키트, 47회 | **42/47** (89%, 성공까지 중앙값 16.3초) |

- 공식 Seed 8(왼쪽 끝 y +58.5 mm, yaw −65°)은 턱을 닫으며 큐브 모서리를 밀어 28 mm 끌었고, 그 뒤 큐브 옆에 머물러 30초를 넘겼다. 회차별 수치는 [`eval/final_hs_c_fold_seed0_9.json`](eval/final_hs_c_fold_seed0_9.json)에 있다.
- 실물 성공은 실행기가 성공으로 멈추고, 마지막 카메라 프레임에서 큐브 밑면 전체가 목표 안에 있는 경우만 셌다. 실패 5회 중 4회는 45° 돌아간 큐브였다.

## 최종 구성

| 항목 | 내용 |
|---|---|
| 실물 키트 | [`jetson_kit_fold9/`](jetson_kit_fold9) (fold9 A 키트) |
| 정책 | `hs_c`: 48차원 관측 → 256 → 256 → 5차원 행동 MLP. Jetson에서는 NumPy로 계산한다 (`models/actor_weights.npz`) |
| 큐브 인식 | YOLO가 큐브를 찾고, YOLO 박스 안에서 HSV로 큐브 윗면 중심을 보정한 뒤 호모그래피로 로봇 좌표로 바꾼다 |
| 실행기 | 정책 출력을 IK로 관절 명령으로 바꾼다. 그 밖에는 입력 보정, 학습과 같은 행동 범위 제한, 쥔 동안 조임 제한(서보 보호), 성공 뒤 정지만 한다. 검사 4회 모두 같은 명령으로 실행한다 |
| 실행 순서 | [`jetson_kit_fold9/JETSON_GUIDE.md`](jetson_kit_fold9/JETSON_GUIDE.md) 맨 위 "검사용 최종 실행" |

## 시스템 구조

```mermaid
flowchart LR
    subgraph JET["Jetson 실행기 · jetson_runner.py"]
        direction LR
        CAM["위 카메라"] --> YOLO["YOLO<br/>큐브 박스"] --> HSV["박스 안 HSV<br/>윗면 중심"] --> HOM["호모그래피<br/>로봇 좌표"]
        JS["관절 상태<br/>/real/joint_states"] --> FK["FK<br/>집게 위치"]
        HOM --> OBS["관측 48차원"]
        FK --> OBS
        OBS --> PI["정책 Actor<br/>NumPy MLP"]
        PI --> ACT["행동 5차원<br/>dx dy dz dpitch 집게"]
        ACT --> IK["5자유도 IK<br/>관절 속도 제한"]
    end
    IK --> ARM["arm_io_node<br/>SO-101 서보"]
    subgraph SIM["학습 · MuJoCo"]
        direction LR
        ENV["PickPlaceEnv"] --> SAC["비대칭 SAC<br/>Actor 48D · Critic 62D"] --> DST["증류<br/>dst6_0 → hs_c"]
    end
    DST -.->|export_jetson| PI
```

- **관측:** 관절 상태 18, 집게 끝 상태 12, 큐브 6, 목표 7, 직전 행동 5차원이다. 큐브를 쥔 동안에는 손목이 큐브를 가리므로 큐브 위치를 집게 FK로 추적한다.
- **행동:** 집게 끝 위치 변화(±6 mm), 기울기 변화(±0.04 rad), 집게 목표 각도이다. 손목 회전은 IK가 두 턱을 수평으로 유지하도록 정한다.
- **실행기 역할:** 관측을 만들고, 안전 제한을 걸고, 성공 뒤에 정지·복귀한다. 정책 출력을 덮어쓰는 규칙은 없다.

## 빠른 시작

**실물 (Jetson).** 자세한 순서는 [`JETSON_GUIDE.md`](jetson_kit_fold9/JETSON_GUIDE.md)를 따른다. 서보 노드를 켜고 토크를 켠 뒤 아래 명령으로 실행한다.

```bash
git clone https://github.com/Jeonsubb/team14-embedded-rl.git
cd team14-embedded-rl/jetson_kit_fold9
python3 jetson_runner.py --mode ros2 --camera csi --hsv-config config/hsv_active.yaml \
    --homography homography.json --show
```

**시뮬레이션 재현 (공식 Seed 0~9, 접힌 자세 시작).** SB3 모델 파일 `policy/hs_c.zip`은 용량 때문에 저장소에 없고 제출 코드 zip에 들어 있다.

```bash
pip install torch                       # CPU 버전으로 충분하다
pip install -r requirements-train.txt
bash sim_fold/eval_final.sh policy/hs_c.zip eval/my_eval.json my_eval.mp4
```

## 학습 과정

```mermaid
flowchart LR
    A["SAC 처음부터<br/>g1 → g2 → g3 → g3b_cur<br/>약 190만 스텝"] --> B["실물 조건 이어 학습<br/>mix1 → zpg → zph → zpr1 → zpp7<br/>약 90만 스텝"]
    B --> C["증류 1~3차<br/>dst6_0 → dst7_3 → dst8_0<br/>(fold7)"]
    C --> D["준비 자세 경유 증류<br/>dst16_c<br/>(fold8)"]
    D --> E["놓기 위치 증류<br/>hs_c<br/>(fold9, 최종)"]
```

| 단계 | 바꾼 점 | 효과 |
|---|---|---|
| SAC 처음부터 학습 | 역방향 커리큘럼, 잡지 않고 밀기 감점, 카메라·관절 잡음과 Lab 410 지연·유격 무작위화 | 접근부터 놓기까지 한 정책으로 학습 |
| 실물 조건 이어 학습 | 높이 90 mm·집게 조임 제한, 가장자리 가상 회전, 놓은 뒤 다시 닫기 감점, 성공 뒤 12초 구간 보상. 붕괴를 막으려고 BC 항(0.4)과 초기 Actor 고정 사용 | 실물 조건 240회 185 → 209 |
| 증류 1~3차 | 선생이 놓는 위치·집기 정렬·빈 집게 회복을 보정하고, 학생은 원래 관측만 보고 따라 함 | 접힌 자세 격자 83.4% → 93.0% |
| 준비 자세 경유 증류 (dst16_c) | 선생은 접힌 자세에서 준비 자세까지 관절 보간으로 간 뒤 dst8_0을 실행 | 오른쪽 큐브 위를 낮게 지나는 회차 50% → 5% |
| 놓기 위치 증류 (hs_c) | 선생은 쥔 동안 큐브 관측을 팔 바깥쪽으로 4.5 mm 옮겨 봄 (실행기 상수 대신 학습으로 보정) | 실물 놓은 위치 x 중앙값 +3.5 → −0.4 mm |

증류 학생은 실행할 때 규칙 없이 신경망 출력만으로 움직인다. 보상 함수, 학습 명령, 검증 도구는 [`docs/TRAINING.md`](docs/TRAINING.md)에 정리했다.

## 키트와 실물 시험 기록

| 폴더 | 정책 | 시작 방식 | 실물 성공 |
|---|---|---|---|
| [`jetson_kit_fold9/`](jetson_kit_fold9) **(최종, A)** | hs_c | 접힌 자세 (YOLO + 박스 안 HSV) | 2026-12-20 **42/47** |
| [`jetson_kit_fold9_yolo/`](jetson_kit_fold9_yolo) (B) | hs_c | 접힌 자세 (YOLO만) | 2026-12-20 34/47 |
| [`jetson_kit_fold8/`](jetson_kit_fold8) | dst16_c | 접힌 자세 | 2026-12-19 14/19 |
| [`jetson_kit_fold/`](jetson_kit_fold) (fold7) | dst8_0 | 접힌 자세 | 2026-12-19 13/15 |
| [`jetson_kit/`](jetson_kit) (v17) | dst8_0 | 고정 경로로 편 뒤 시작 | 미시험 (같은 방식의 v11은 2026-12-10 15/21) |

A와 B는 같은 자리에 큐브를 번갈아 놓고 비교했다. B가 진 이유는 대부분 하나였다. 집게가 큐브에 다가가면 YOLO 박스가 집게까지 감싸며 커져, 큐브 추정 위치가 16~21 mm 튀었다(5회). A는 쥐기 전 추정 위치의 흔들림이 47회 모두 3.4 mm 이하였다.

## 저장소 구조

| 경로 | 내용 |
|---|---|
| `jetson_kit_fold9/` | 최종 실물 키트: 실행기 `jetson_runner.py`, 서보 노드 `arm_io_node.py`, 정책 가중치, 보정 파일, 안내서 |
| `jetson_kit_fold9_yolo/`, `jetson_kit_fold8/`, `jetson_kit_fold/`, `jetson_kit/` | 비교·기록용 이전 키트 |
| `src/` | 학습 환경 `env.py`, 보상 `reward.py`, 성공 판정 `task_metrics.py`, IK `kinematics.py`, 비대칭 SAC 정책, 학습·평가·Jetson 내보내기 |
| `sim_fold/` | 접힌 자세 시작 시뮬레이션(`src/`에 접힌 자세 시작과 IK 보강을 더한 판)과 공식 Seed 평가 `eval_final.sh` |
| `config/` | 관절 한계·속도·준비 자세(`control.yaml`), 큐브·목표·시작 구역·성공 판정(`task.yaml`) |
| `models/` | MuJoCo 장면과 SO-101 로봇 모델 |
| `scripts/` | 단계별 SAC 학습 스크립트 |
| `eval/` | 공식 Seed 0~9 평가 결과 (`final_hs_c_fold_seed0_9.json`이 최종) |
| `tools/` | 실물 실행기를 MuJoCo 위에서 그대로 돌리는 검증 하네스 |
| `tests/` | 단위 테스트 |
| `docs/` | 학습 세부 사항(`TRAINING.md`)과 그림 |

## 과제 규정 준수

- 접근부터 해제까지 모든 관절 명령을 정책 신경망 하나가 결정한다. 증류에 쓴 선생 규칙은 학습 데이터를 만들 때만 썼다.
- 실행기에는 정책 행동을 바꾸는 규칙이 없다. 한 번도 켜지지 않은 멈춤 탐색과 꺼 두었던 보정 옵션(먼 쪽 회전 확대, 조준 보정, 중력 처짐 보정 등)은 코드에서 지웠다.
- Actor 입력에는 실물에서 얻을 수 있는 값만 넣는다. 시뮬레이터 내부 상태는 Critic과 보상에만 쓴다.
- 처음 탐지는 항상 YOLO가 한다. HSV는 YOLO 박스 주변(각 변 25% 여유) 안에서만 중심 보정에 쓴다 (조교 답변 Q8).
- 가장자리 큐브 좌표 회전은 학습과 같은 최대 2.58°만 쓴다 (조교 답변 Q11).
- 공식 평가 Seed 0~9는 최종 검증에만 썼다. 모델 선택에는 개발용 시드만 썼다.
- 실물 `wrist_roll`은 카메라 선이 감기지 않는 양수 구간(+1.04~+2.19 rad)만 명령한다.
- 검사 4회는 같은 키트, 같은 옵션으로 실행한다 (조교 답변 Q1).

## 팀과 역할

| 팀원 | 담당 | 주요 산출물 | 브랜치 |
|---|---|---|---|
| 박태훈 | MuJoCo 환경, 역기구학, 시뮬레이션·실물 제어기 | `models/`, `src/kinematics.py`, `config/control.yaml`, `arm_io_node.py`, `hardware_interface.py` | `taehoon` |
| 정서영 | 학습 환경, 관측·행동 공간, 학습과 성능 최적화 | `src/env.py`, `src/asymmetric_policy.py`, `src/train.py`, `src/evaluate.py`, 이어 학습·증류 모델 | `seoyoung` |
| 전동훈 | 큐브 인식, 카메라 보정, 시뮬레이션·실물 관측 연동 | `src/vision.py`, `camera_io.py`, `calibrate_*.py`, `jetson_runner.py`, `tools/fake_ros_sim.py`, Jetson 키트 | `donghun` |
| 공동 | 보상 설계, 실물 통합, 비교실험, 결과 분석 | `src/reward.py`, `src/task_metrics.py`, `config/task.yaml` | `main` |

## 협업 규칙

1. 각자 이름 브랜치에서 작업하고, `main`에는 Pull Request로 병합한다.
2. 학습을 돌린 커밋과 PR에는 실행 설정(명령, 스텝, 시드), 결과(성공률, 실패 유형), 바꾼 이유를 적는다.
3. 모델 가중치(`*.zip`, `*.pt`, `*.npz`), 학습 로그(`runs/`), 영상(`*.mp4`)은 git에 올리지 않는다. Jetson에서 clone해 바로 실행하는 키트의 `models/` 가중치만 예외로 올린다.
