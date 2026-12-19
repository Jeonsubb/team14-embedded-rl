# Advanced Pick-and-place (RL / SAC) — 14조 텀프로젝트

무작위 위치·방향의 25 mm 큐브를 **SAC 강화학습 정책**으로 집어 → 들어 올려 → 운반해 → 50×50 mm 목표 영역에 내려놓는다.

> 처음 보는 사람은 **[설명서_처음부터_따라하기.md](설명서_처음부터_따라하기.md)** 부터 읽는다.
> 이 폴더 코드는 개인 노트북에서 작성만 했고, **실행·검증은 실습실 PC(WSL)와 Jetson에서** 한다.
> (`tests/test_success.py` 성공 판정 테스트만 노트북에서 통과 확인함)

## 폴더 구성

```text
advanced_pick_place/
├── README.md                         (이 파일) 명령어 요약
├── 설명서_처음부터_따라하기.md          초보자용 전체 설명서
├── sim/                              ── 실습실 PC(WSL): 시뮬레이션·학습·평가·영상
│   ├── config.yaml                   과제 조건·제어·보상·학습 설정 (모든 숫자는 여기)
│   ├── requirements.txt              week12와 같은 버전
│   ├── models/                       pick_scene.xml(큐브 1개+목표 영역) + week13 로봇 모델
│   ├── pick_place/
│   │   ├── geometry.py               큐브 꼭짓점·yaw 계산          (시뮬·실물 공용)
│   │   ├── robot.py                  FK/IK, action→관절 목표, 손목 정렬 (시뮬·실물 공용)
│   │   ├── observation.py            28차원 관측                   (시뮬·실물 공용)
│   │   ├── success.py                과제 성공 판정기 (보상과 분리)
│   │   ├── reward.py                 simple(기본) / staged(개선) 보상
│   │   ├── env.py                    PickPlaceEnv (Gymnasium)
│   │   ├── scripted.py               환경 검증용 정답 동작 + 시범 데이터 (RL 아님)
│   │   ├── check_env.py              학습 전 환경 점검
│   │   ├── train.py                  SAC 학습
│   │   ├── evaluate.py               Seed 평가 → CSV/JSON
│   │   ├── record_video.py           제출용 10회 영상 + 결과표
│   │   └── view.py                   MuJoCo Viewer로 보기
│   └── tests/test_success.py         성공 판정 테스트 (numpy만 필요)
├── real/pick_place_real/             ── ROS 2 패키지 (PC와 Jetson 양쪽에 빌드)
│   ├── config/real.yaml              카메라 색·보정·정책 실행 설정
│   ├── launch/vision.launch.py       [Jetson] 카메라 + 큐브 위치
│   ├── launch/policy.launch.py       [PC] 정책 실행
│   ├── pick_place_real/cube_detector.py   HSV 검출 + Homography
│   ├── pick_place_real/cube_pose_node.py  /top_cam → /pick/cube_pose
│   ├── pick_place_real/policy_runner.py   관측→정책→IK→/joint_targets
│   ├── pick_place_real/save_snapshot.py   카메라 한 장 저장
│   └── tools/calibrate_homography.py      체커 꼭짓점 클릭 → Homography
└── docs/                             실험 기록·문제 기록·보고서 목차
```

## 명령어 요약 (실습실 PC, `~/pick/advanced_pick_place/sim` 에서)

```bash
python3 -m tests.test_success                         # 1. 성공 판정 테스트
python3 -m pick_place.check_env                       # 2. 환경 점검
python3 -m pick_place.view --scripted --seed 0        # 3. 정답 동작 눈으로 보기
python3 -m pick_place.scripted --episodes 10          # 4. 정답 동작 성공률 (대부분 성공해야 다음 단계)
python3 -m pick_place.train --run-name smoke --steps 3000               # 5. 짧은 학습 (동작 확인)
python3 -m pick_place.train --run-name simple_v1 --reward simple                         # 6. 기본 방법
python3 -m pick_place.train --run-name staged_demo_v1 --reward staged --demo-episodes 30 # 7. 개선 방법
python3 -m pick_place.evaluate --run simple_v1 --seeds comparison      # 8. 비교 (같은 Seed 50회)
python3 -m pick_place.evaluate --run staged_demo_v1 --seeds comparison
python3 -m pick_place.evaluate --run staged_demo_v1 --seeds final      # 9. 과제 Seed 0~9
python3 -m pick_place.record_video --run staged_demo_v1                # 10. 제출 영상
```
