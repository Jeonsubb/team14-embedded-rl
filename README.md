# 14조 임베디드 시스템 텀프로젝트: Advanced Pick-and-place

박태훈 · 정서영 · 전동훈

MuJoCo 시뮬레이터에서 무작위 위치에 놓인 25 mm 큐브 하나를 집어 들어 올린 뒤, 목표 영역(중심 (0.390, 0.000) m, 50 × 50 mm)까지 운반하여 내려놓는 정책을 강화학습으로 학습한다. 학습한 정책은 수업용 SO-101 실물 로봇에 적용하고, 시뮬레이션과 실물에서 같은 성공 조건으로 평가한다. 검사일은 2026-12-21(월)이다.

## 현재 저장소 내용

지금은 정책 함수만 올려 두었다. 환경, 보상, 학습, 평가, 실물 실행 코드는 각자 브랜치에서 작업한 뒤 순서대로 추가한다.

| 파일 | 설명 |
|---|---|
| `src/asymmetric_policy.py` | SB3 SAC용 비대칭 Actor-Critic 정책 (`AsymmetricSACPolicy`) |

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
