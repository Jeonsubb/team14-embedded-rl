[미리보기 키트 v3] emb_tp_v4_pos_preview  (2026-12-08 생성)

정책: runs/v4_pos_g3b_cur/ckpt_200000.zip
  - 손목 양수 분기(+1.62 rad) 모델에 3b단계(Lab 410 서보 지연·유격·처짐, 작업판 잔여 오차, 관측 오프셋)를
    세기를 0.2 -> 1.0으로 서서히 올리며 학습한 모델입니다.
  - 시뮬 24회: Lab 410 실측값 조건 19회 성공, 무작위화 조건 18회 성공 (v2 모델은 실측값 조건 0회)
  - 접힌 자세 시작 + 이 실행기로 시뮬 로봇을 구동한 시험: 시드 0~9 중 10회 성공

v2와 달라진 점: 시작 자세 (조교 안내: 팔을 접은 상태에서 시작)
  1. 토크를 켜기 전에 팔을 접은 자세로 둡니다. 실행기는 그 자세를 시작 자세로 기억합니다.
  2. [OBSERVE] 팔이 접힌 채로 큐브를 8프레임 연속 검출해 위치를 확정합니다. (팔이 카메라를 가리지 않는 상태)
  3. [UNFOLD] 약 4~5초 동안 준비 자세로 폅니다. 큐브 구역 위에서는 집게가 50 mm 이상 떠 있는 경로만 씁니다.
  4. [START] RL 추론. 집게가 열린 동안 팔에 일부 가려 면적이 줄어든 검출은 큐브 위치 갱신에 쓰지 않습니다.
  5. [SUCCESS] 큐브를 목표 안에 놓은 상태가 1초 유지되면 정책을 멈춥니다. (끄기: --no-success-stop)
  6. [RETURN] 집게를 12 cm 높이로 들어 올린 뒤 처음 자세로 돌아옵니다. (끄기: --no-return-home)
  Ctrl+C로 멈추면 그 자리에서 멈추고 복귀하지 않습니다.

v2와 같은 점
  - 작업판 회전 보정([CALIB] 줄), 그리퍼 +0.15 rad 변환, 손목 안전 구간 [0.05, 2.90] 검사, flip-method 2, 파란 큐브 HSV

실행 순서 (자세한 명령은 JETSON_GUIDE.md)
  1. 터미널 1: python3 arm_io_node.py --joints config/joints.yaml
  2. 토크 OFF로 python3 check_zero_pose.py -> 두 턱 수평일 때 wrist_roll 약 +1.62인지 확인 (음수면 중단)
  3. python3 calibrate_arm_camera.py ... --out homography.json  (5점 큐브-터치 보정)
  4. 팔을 접은 자세로 두고 python3 jetson_runner.py --dry-run ...
     -> [HOME] 접힌 자세, [OBSERVE] 큐브 좌표가 실제 위치와 맞는지 확인
  5. 팔을 접은 자세로 두고 토크 ON -> python3 jetson_runner.py --mode ros2 ... --show -> Enter

끝나면 logs/ 폴더의 trial_*.csv 와 trial_*.mp4 를 가져와 주세요. 이제 CSV에 단계(observe/unfold/policy/return)와
검출 면적이 함께 기록되어, 어느 단계에서 큐브가 가려졌는지 확인할 수 있습니다.
(CSV의 cube/관절 값은 정책 기준 좌표입니다: 그리퍼 -0.15 rad, shoulder_pan은 작업판 보정각만큼 뺀 값)
