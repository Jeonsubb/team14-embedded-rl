[미리보기 키트] emb_tp_v4_pos_preview  (2026-12-08 생성)

정책: runs/v4_pos_g2/best_model_step100k.zip
  - 손목 양수 분기(+1.62 rad)로 처음부터 다시 학습한 2단계 모델입니다.
  - 아직 3단계(센서 잡음·지연·실측값 무작위화) 학습 전입니다.
  - 시뮬 24회 결과: 잡음 없음 22회 성공 / 관절 잡음만 8회 / 카메라 잡음·지연 0회 / Lab 410 실측값 조건 0회
  - 실물에서는 큐브를 들었다 놓는 동작이 반복될 가능성이 큽니다.
    이 키트는 연결 점검(손목 방향, 그리퍼 보정, 카메라 좌표, ROS 루프)용으로 쓰세요.

이전 키트와 달라진 점 (Lab 410 실측 반영)
  - wrist_roll 한계 [+1.04, +2.19], 준비 자세 +1.62. joints.yaml은 [0.05, 2.90] 밖 명령을 거부합니다.
  - jetson_runner.py는 시작할 때 실물 손목이 [0.05, 2.90] 밖이면 실행하지 않고 종료합니다.
  - 그리퍼: 실물 읽음값 = 시뮬 각도 + 0.15 rad (config/control.yaml의 real_minus_sim_rad). 자동으로 변환합니다.
  - 카메라 --flip-method 기본값 2(180도), HSV 기본값 파란 큐브.
  - config/homography_lab410_20261208.json: 12-08 큐브-터치 보정 사본(당일 재보정이 원칙).

실행 순서 (자세한 명령은 JETSON_GUIDE.md)
  1. 터미널 1: python3 arm_io_node.py --joints config/joints.yaml
  2. 토크 OFF로 python3 check_zero_pose.py -> 두 턱 수평일 때 wrist_roll 약 +1.62인지 확인 (음수면 중단)
  3. python3 calibrate_arm_camera.py ... --out homography.json  (큐브-터치 보정. 체커보드 보정만 쓰면 Y가 2~3 cm 어긋남)
  4. python3 jetson_runner.py --dry-run ...  -> 큐브 좌표가 실제 위치와 맞는지 확인
  5. python3 jetson_runner.py --mode ros2 ...  (이상하면 즉시 Ctrl+C)

끝나면 logs/ 폴더의 trial_*.csv 와 trial_*.mp4 를 가져와 주세요. 실패 원인 분석에 씁니다.
