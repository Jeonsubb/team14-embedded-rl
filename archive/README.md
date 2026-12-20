# 초기 팀 키트 아카이브 (`emb_tp_v4_team_kit`)

초기 개발 단계(2026-12-04)에 작성해 팀 공통 베이스로 공유한 `emb_tp_v4_team_kit` 원본입니다.

- `.gitignore` 규칙에 따라 대용량 모델 가중치(`*.zip`, `*.pt`, `*.npz`) 5개는 제외했습니다.
- 이 초기본은 12/8 Lab 410 실측(`../data/README.md`) 이전 설정을 포함하므로, 실물 실행은 `main` 브랜치의 최종 키트를 사용합니다.
- 자세한 설명은 [`emb_tp_v4_team_kit/README.md`](./emb_tp_v4_team_kit/README.md)를 참고합니다.

## 주요 구성

| 구성 | 파일 | 내용 |
|---|---|---|
| MuJoCo 환경·모델 | `models/`, `models/pick_place_scene.xml` | SO-101 로봇 모델 및 Advanced 단일 큐브·50×50 mm 목표 영역 장면 |
| 5자유도 FK/IK | `src/kinematics.py`, `jetson_kit/kinematics.py` | 순수 NumPy 해석 FK, 두 턱 중점(`jaw_pads`), 두 턱 수평 유지 5자유도 DLS IK *(접힌 자세 IK 교착 보강은 이후 `main`에 반영)* |
| 관절·제어 설정 | `config/control.yaml`, `config/task.yaml` | 관절 한계·속도·준비 자세(`ready_rad`), EE 작업 공간, 과제 시작·목표 기하 |
| 실물 제어 노드 | `jetson_kit/arm_io_node.py`, `jetson_kit/hardware_interface.py`, `jetson_kit/jetson_runner.py` | 20 Hz ROS2 서보 입출력, 시리얼 통신, NumPy 정책 실행 및 보정 도구 |
| 학습·평가·로그 | `src/`, `pretrained/v4/logs/`, `scripts/`, `tests/` | 비대칭 SAC 환경·보상·성공 판정, 초기 `v4` 공식 `Seed 0~9` 평가 로그, 단위 테스트 |
