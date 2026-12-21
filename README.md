<div align="center">

# 14조 Advanced Pick-and-place

**접힌 자세에서 팔을 펴고, 큐브를 집어, 50 mm 목표 안에 내려놓기까지.<br/>SAC로 학습한 정책 하나가 모든 관절 명령을 결정합니다.**

임베디드시스템설계및실험 텀프로젝트 · 003분반 14조 · 박태훈 · 정서영 · 전동훈

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](docs/REPRODUCE.md#1-환경)
[![MuJoCo](https://img.shields.io/badge/MuJoCo-3.11-0A66C2)](https://mujoco.org)
[![Stable-Baselines3](https://img.shields.io/badge/Stable--Baselines3-SAC-6E40C9)](https://github.com/DLR-RM/stable-baselines3)
[![ROS 2](https://img.shields.io/badge/ROS_2-rclpy-22314E?logo=ros&logoColor=white)](jetson_kit_fold9/arm_io_node.py)
[![Jetson](https://img.shields.io/badge/NVIDIA-Jetson-76B900?logo=nvidia&logoColor=white)](jetson_kit_fold9/JETSON_GUIDE.md)
[![YOLO](https://img.shields.io/badge/YOLO11-pose-111F68)](jetson_kit_fold9/vision.py)

[결과](#결과) · [시스템 구조](#시스템-구조) · [빠른 시작](#빠른-시작) · [학습 과정](#학습-과정) · [실물 시험](#키트와-실물-시험) · [문서](#문서) · [팀](#팀과-역할)

<img src="docs/images/sim_seed0_demo.gif" width="760" alt="시뮬레이션 공식 Seed 0: 접힌 자세에서 출발한 최종 정책이 큐브를 집어 목표에 내려놓는 장면"/>

<sub>시뮬레이션 공식 Seed 0 (2배속). 접힌 자세에서 출발한 최종 정책 <code>hs_c</code>가 큐브를 집어 왼쪽 위 목표에 내려놓고 2초를 유지한다. 왼쪽은 위 카메라 시점, 오른쪽은 옆 시점이다.</sub>

</div>

---

## 결과

<div align="center">

| 시뮬레이션 공식 Seed 0~9 | 시뮬레이션 확장 평가 | 실물 Lab 410 (2026-12-20) |
|:---:|:---:|:---:|
| <h3>9 / 10</h3> | <h3>948 / 1020</h3> | <h3>42 / 47</h3> |
| 실물과 같은 접힌 자세 시작<br/>성공 회차 평균 16.0초 | 시작 구역 전체 92.9%<br/>격자·무작위·구석·45° 고정 | 최종 키트 89%<br/>성공까지 중앙값 16.3초 |

</div>

- **시뮬레이션 공식 평가**는 제출 영상과 같은 조건이다. 실패한 Seed 8(왼쪽 끝 y +58.5 mm, yaw −65°)에서는 턱을 닫으며 큐브 모서리를 밀어 28 mm 끌었고, 그 뒤 큐브 옆에 머물러 30초를 넘겼다. 회차별 수치는 [`eval/final_hs_c_fold_seed0_9.json`](eval/final_hs_c_fold_seed0_9.json)에 있다.
- **확장 평가**는 시작 구역 격자 420회, 무작위 200회, 구석 120회, 45° 고정 280회를 더한 1020회이다.
- **실물 성공**은 실행기가 성공으로 멈추고, 마지막 카메라 프레임에서 큐브 밑면 전체가 목표 안에 있는 경우만 셌다. 실패 5회 중 4회는 45° 돌아간 큐브였다.

## 핵심 아이디어

| | |
|---|---|
| **정책 하나가 전부 결정** | 팔을 펴는 동작, 접근, 집기, 운반, 내려놓기, 놓기를 한 정책이 연속해서 결정한다. 성공 뒤 접힌 자세로 돌아가는 동작을 빼면 단계별 규칙이나 고정 경로가 없다. |
| **비대칭 SAC** | Actor는 실물에서 얻을 수 있는 48차원 관측만 보고, Critic은 시뮬레이터 내부 상태를 더한 62차원 관측을 본다. Jetson에는 Actor만 NumPy로 옮긴다. |
| **실물 조건 이어 학습과 증류** | 처음 학습할 때부터 Lab 410의 지연·유격과 카메라·관절 잡음을 무작위로 넣었고, 이어 학습에서는 높이·집게 조임 제한과 카메라 가림을 더했다. 그다음 선생 정책이 놓는 위치와 집기 정렬을 보정한 행동을 학생 정책이 따라 배우게 했다. 실행할 때는 학생 신경망의 출력만 쓴다. |
| **YOLO + HSV 큐브 인식** | YOLO가 큐브를 찾고, YOLO 박스 주변(각 변 25% 여유) 안에서만 HSV로 윗면 중심을 다듬는다. 큐브를 쥔 동안에는 손목이 큐브를 가리므로 큐브 위치를 집게 FK로 추적한다. |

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
    DST -.->|Actor 가중치 NumPy 내보내기| PI
```

| 구성 | 내용 |
|---|---|
| 관측 (48차원) | 관절 상태 18, 집게 끝 상태 12, 큐브 6, 목표 7, 직전 행동 5 |
| 행동 (5차원) | 집게 끝 위치 변화 dx·dy·dz(±6 mm), 기울기 변화(±0.04 rad), 집게 목표 각도(0.04~0.68 rad). 손목 회전은 IK가 두 턱을 수평으로 유지하도록 정한다 |
| 정책 망 | Actor와 Critic 모두 256 → 256 MLP. 실물에서는 `models/actor_weights.npz`를 NumPy로 계산한다 |
| 보상 | 단계 퍼텐셜 차이(3.0 × ΔΦ, Φ 최대 10) + 단계별 첫 달성 보너스 + 성공 +25 + 잡지 않고 밀기 같은 행동 감점. 자세한 표는 [TRAINING.md](docs/TRAINING.md#보상-함수) |
| 실행기 역할 | 관측을 만들고, 학습과 같은 행동 범위 제한과 쥔 동안 조임 제한(서보 보호)을 걸고, 성공 뒤에 정지·복귀한다. 정책 출력을 덮어쓰는 규칙은 없다 |

## 빠른 시작

<table>
<tr>
<th width="50%">시뮬레이션 평가 (공식 Seed 0~9)</th>
<th width="50%">실물 실행 (Jetson, Lab 410)</th>
</tr>
<tr>
<td>

```bash
git clone https://github.com/Jeonsubb/team14-embedded-rl.git
cd team14-embedded-rl
pip install torch      # CPU 버전으로 충분
pip install -r requirements-train.txt
bash sim_fold/eval_final.sh policy/hs_c.zip \
    eval/my_eval.json my_eval.mp4
```

최종 정책 `policy/hs_c.zip`이 저장소에 들어 있어 clone한 뒤 바로 돌릴 수 있다. 결과는 9/10이고 제출 영상과 같다.

</td>
<td>

```bash
git clone https://github.com/Jeonsubb/team14-embedded-rl.git
cd team14-embedded-rl/jetson_kit_fold9
python3 jetson_runner.py --mode ros2 --camera csi \
    --hsv-config config/hsv_active.yaml \
    --homography homography.json --show
```

서보 노드와 토크를 먼저 켠다. 보정과 전체 순서는 [`JETSON_GUIDE.md`](jetson_kit_fold9/JETSON_GUIDE.md) 맨 위 "검사용 최종 실행"을 따른다.

</td>
</tr>
</table>

설치 버전, 비교용 모델 실행, 학습 재현은 [docs/REPRODUCE.md](docs/REPRODUCE.md)에 정리했다.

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

증류 학생은 실행할 때 규칙 없이 신경망 출력만으로 움직인다. 단계별 모델은 모두 [`policy/`](policy)에 있고, 보상 함수와 학습 명령은 [docs/TRAINING.md](docs/TRAINING.md)에 있다.

## 키트와 실물 시험

| 폴더 | 정책 | 시작 방식 | 실물 성공 |
|---|---|---|:---:|
| [`jetson_kit_fold9/`](jetson_kit_fold9) **(최종, A)** | hs_c | 접힌 자세 (YOLO + 박스 안 HSV) | 2026-12-20 **42/47** |
| [`jetson_kit_fold9_yolo/`](jetson_kit_fold9_yolo) (B) | hs_c | 접힌 자세 (YOLO만) | 2026-12-20 34/47 |
| [`jetson_kit_fold8/`](jetson_kit_fold8) | dst16_c | 접힌 자세 | 2026-12-19 14/19 |
| [`jetson_kit_fold/`](jetson_kit_fold) (fold7) | dst8_0 | 접힌 자세 | 2026-12-19 13/15 |
| [`jetson_kit/`](jetson_kit) (v17) | dst8_0 | 고정 경로로 편 뒤 시작 | 미시험 (같은 방식의 v11은 2026-12-10 15/21) |

A와 B는 같은 자리에 큐브를 번갈아 놓고 비교했다. B가 진 이유는 대부분 하나였다. 집게가 큐브에 다가가면 YOLO 박스가 집게까지 감싸며 커져, 큐브 추정 위치가 16~21 mm 튀었다(5회). A는 쥐기 전 추정 위치의 흔들림이 47회 모두 3.4 mm 이하였다.

회차별 실행 기록 CSV는 [`experiments/real_logs/`](experiments/real_logs)에 있다. 폴더와 보고서 표의 대응은 [docs/REPORT_EVIDENCE.md](docs/REPORT_EVIDENCE.md#실물-시험-기록-experimentsreal_logs)에 정리했다.

## 저장소 구조

```text
team14-embedded-rl/
├── jetson_kit_fold9/       최종 실물 키트 (A): 실행기, 서보 노드, 정책 가중치, 보정 파일, 안내서
├── jetson_kit_fold9_yolo/  비교용 B 키트 (YOLO만 사용)
├── jetson_kit_fold8/       이전 키트 fold8
├── jetson_kit_fold/        이전 키트 fold7
├── jetson_kit/             이전 키트 v17 (준비 자세 시작)
├── policy/                 SB3 SAC 모델: 최종 hs_c와 증류 단계별 모델
├── src/                    학습 환경, 보상, 성공 판정, IK, 비대칭 SAC 정책, 학습·평가
├── sim_fold/               접힌 자세 시작 시뮬레이션과 공식 Seed 평가 eval_final.sh
├── config/                 관절 한계·속도·준비 자세, 큐브·목표·시작 구역·성공 판정
├── models/                 MuJoCo 장면과 SO-101 로봇 모델
├── scripts/                단계별 SAC 학습 스크립트
├── experiments/            증류·평가·분석 도구와 실물 시험 기록 CSV
├── tools/                  실물 실행기를 MuJoCo 위에서 그대로 돌리는 검증 하네스
├── data/                   Lab 410 실물 측정 수집 스크립트
├── eval/                   공식 Seed 0~9 평가 결과 (final_hs_c_fold_seed0_9.json이 최종)
├── tests/                  단위 테스트
└── docs/                   학습 세부 사항, 재현 방법, 보고서 근거, 그림
```

## 문서

| 문서 | 내용 |
|---|---|
| [docs/TRAINING.md](docs/TRAINING.md) | 비대칭 정책 구조, 보상 함수 전체 표, SAC 학습·평가 명령 |
| [docs/REPRODUCE.md](docs/REPRODUCE.md) | 설치 버전, 시뮬레이션 평가, 실물 실행, 학습 재현 순서 |
| [docs/REPORT_EVIDENCE.md](docs/REPORT_EVIDENCE.md) | 보고서 절마다 근거가 된 코드·모델·평가 결과·실물 기록 |
| [jetson_kit_fold9/JETSON_GUIDE.md](jetson_kit_fold9/JETSON_GUIDE.md) | Jetson 설치, 카메라·관절 보정, 검사용 실행 순서 |
| [policy/README.md](policy/README.md) | 모델 파일별 단계와 평가 결과 |
| [experiments/README.md](experiments/README.md) | 실험 도구와 실물 기록 폴더 안내 |
| [data/README.md](data/README.md) | Lab 410 실물 측정 데이터와 YOLO 실습 자료 |

## 과제 규정 준수

- 접근부터 해제까지 모든 관절 명령을 정책 신경망 하나가 결정한다. 증류에 쓴 선생 규칙은 학습 데이터를 만들 때만 썼다.
- 실행기에는 정책 행동을 바꾸는 규칙이 없다. 한 번도 켜지지 않은 멈춤 탐색과 꺼 두었던 보정 옵션(먼 쪽 회전 확대, 조준 보정, 중력 처짐 보정 등)은 코드에서 지웠다.
- Actor 입력에는 실물에서 얻을 수 있는 값만 넣는다. 시뮬레이터 내부 상태는 Critic과 보상에만 쓴다.
- 처음 탐지는 항상 YOLO가 한다. HSV는 YOLO 박스 주변(각 변 25% 여유) 안에서만 중심 보정에 쓴다.
- 가장자리 큐브 좌표 회전은 학습과 같은 최대 2.58°만 쓴다.
- 공식 평가 Seed 0~9는 최종 검증에만 썼다. 모델 선택에는 개발용 시드만 썼다.
- 실물 `wrist_roll`은 카메라 선이 감기지 않는 양수 구간(+1.04~+2.19 rad)만 명령한다.
- 검사 4회는 같은 키트, 같은 옵션으로 실행한다.

## 팀과 역할

| 팀원 | 담당 | 주요 산출물 | 브랜치 |
|---|---|---|---|
| 박태훈 | MuJoCo 환경, 역기구학, 시뮬레이션·실물 제어기, Lab 410 실물 측정 | `models/`, `src/kinematics.py`, `config/control.yaml`, `arm_io_node.py`, `hardware_interface.py`, `data/collect_lab410.py` | `taehoon` |
| 정서영 | 학습 환경, 관측·행동 공간, 학습과 성능 최적화 | `src/env.py`, `src/asymmetric_policy.py`, `src/train.py`, `src/evaluate.py`, 이어 학습·증류 모델 | `seoyoung` |
| 전동훈 | 큐브 인식, 카메라 보정, 시뮬레이션·실물 관측 연동 | `src/vision.py`, `camera_io.py`, `calibrate_*.py`, `jetson_runner.py`, `tools/fake_ros_sim.py`, Jetson 키트 | `donghun` |
| 공동 | 보상 설계, 실물 통합, 비교실험, 결과 분석 | `src/reward.py`, `src/task_metrics.py`, `config/task.yaml` | `main` |

## 협업 규칙

1. 각자 이름 브랜치에서 작업하고, `main`에는 Pull Request로 병합한다.
2. 학습을 돌린 커밋과 PR에는 실행 설정(명령, 스텝, 시드), 결과(성공률, 실패 유형), 바꾼 이유를 적는다.
3. 학습 로그(`runs/`), 중간 체크포인트, 영상(`*.mp4`)은 git에 올리지 않는다. Jetson에서 clone해 바로 실행하는 키트의 `models/` 가중치와, 보고서에 나오는 단계별 정책(`policy/*.zip`)만 예외로 올린다.
