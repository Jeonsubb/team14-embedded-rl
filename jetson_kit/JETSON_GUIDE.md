# Lab 410 Jetson 실물 로봇팔 실행 가이드 (V4 — 48D Pure NumPy RL)

> **이 문서만 위에서 아래로 명령어를 복사·붙여넣기하면**
> 키트 받기 → 환경 점검 → 서보 영점 확인 → 카메라/검출기 확인 → 60초 5점 보정 → 토크 OFF 드라이런 → 실물 로봇팔 구동 → 실행 영상/CSV 확인까지 한 번에 완료할 수 있습니다.
>
> - **학습된 정책**: V4 100% 순수 Scratch 비대칭 SAC (48D 실기 센서 Actor만 포함, `PyTorch / MuJoCo / SB3` 없이 NumPy만으로 `~0.5 ms/step` 실행)
> - **하드웨어 안전**: 차분한 서보 속도 (`[0.20, 0.20, 0.20, 0.28, 0.35, 0.48] rad/s`, 공식 `week10` 한계의 57~80%) + `wrist_roll ∈ [+1.04, +2.19]` 3중 클램프 (Lab 410 실측: 음수 roll은 손목 카메라 선을 감으므로 금지, `joints.yaml`도 `[0.05, 2.90]` 밖 명령을 거부) + `colcon build` 불필요 독립 서보 노드 내장!

---

## Lab 410 실측값 반영 사항 (2026-12-08, `lab410_shared_data`)

| 항목 | 실측 | 키트 반영 |
|---|---|---|
| 손목 회전(`wrist_roll`) | 카메라 선이 안전한 구간은 `[+0.04, +2.91] rad`. 음수를 명령하면 손목이 180° 돌며 선이 감김 | 정책은 양수 분기(준비 자세 `+1.62`, 한계 `[+1.04, +2.19]`)로 다시 학습. `joints.yaml`은 `[0.05, 2.90]` 밖 명령을 거부. `jetson_runner.py`는 시작할 때 손목이 이 구간 밖이면 실행을 중단 |
| 그리퍼 각도 | 실물 읽음값 = 시뮬 각도 + `0.15 rad` (완전히 닫으면 `-0.0245`, 큐브를 물면 `~0.30`) | `control.yaml`의 `real_minus_sim_rad`로 `jetson_runner.py`가 읽을 때 빼고 보낼 때 더함 |
| 탑 카메라 방향 | 180° 뒤집어야 도면과 일치 | 모든 스크립트의 `--flip-method` 기본값을 `2`로 변경 |
| 파란 큐브 색 | H 93~119, S 90 이상, V 45~215 | `config/hsv_default.yaml`을 `(93, 90, 45)~(119, 255, 255)`로 변경 |
| 작업판과 로봇 베이스 | 작업판이 로봇 기준 약 -3.3~-4° 돌아가 있고, 목표 중심이 로봇 좌표 `(396, -28) mm` | `jetson_runner.py`가 핸드아이 보정점으로 작업판 회전각을 계산해, 그만큼 `shoulder_pan`을 가상으로 보정하고 큐브·목표 좌표를 같은 각도로 돌립니다(실행할 때 `[CALIB] 작업판 회전 ...` 줄 출력). 보정 뒤 남는 오차(Lab 410 기준 목표 약 `(+7, -7) mm`)는 학습할 때 회전 `±2°`, 이동 `x -6~+14 mm`, `y -12~+8 mm`로 무작위로 줌. 끄려면 `--no-board-align` |
| 서보 응답 | 지연 약 0.2 s, 방향에 따라 바뀌는 오차 ±0.01 rad, 어깨·팔꿈치 처짐 최대 0.03·0.055 rad | 학습할 때 지연 0.06~0.28 s, 유격 0~0.01 rad, 처짐을 무작위로 줌 |
| 관절 영점 | 12-08 실물 시험에서 집게가 큐브 바로 위까지 갔지만 명령보다 약 6 mm 높은 곳에서 더 내려가지 못하고 집기를 반복함. 큐브-터치 보정 6점(턱 끝을 작업판에 댄 자세)을 시뮬에 넣으면 턱 끝이 작업판보다 12~21 mm 떠 있는 것으로 계산됨 = 실물 관절 영점이 시뮬과 다름 | `config/joints.yaml`의 `zero_offset_rad`에 `shoulder_lift +0.0368`, `elbow_flex -0.0210`, `wrist_flex +0.0965` rad를 넣었습니다 (6점 맞춤, 높이 잔차 RMS 2.6 mm). 보정 후 작업판 정렬의 남는 이동이 `(+8.9, -0.5)` mm에서 `(+0.1, -0.9)` mm로 줄었습니다. **이 값으로 `arm_io_node.py`를 다시 실행해야 하고, 그 전에 만든 `homography.json`은 쓰면 안 됩니다** (Step 4를 다시 하거나, 보정 좌표로 다시 계산한 `config/homography_lab410_20261208.json` 사용. 원본은 `..._raw.json`) |
| 시작 자세 | 팔을 접은 상태(사진의 접힘 자세)에서 시작해야 함. 팔을 뻗은 자세에서는 팔과 손목 카메라가 큐브를 가림 | `jetson_runner.py`가 접힌 자세에서 큐브 위치를 먼저 확정(8프레임 연속 검출)한 뒤 약 4~5초 동안 준비 자세로 펴고 RL을 시작합니다. 펴는 경로는 큐브 구역 위에서 집게가 50 mm 이상 떠 있도록 미리 검사합니다. 집게가 열린 동안에는 팔에 일부 가려 면적이 줄어든 검출로 큐브 위치를 바꾸지 않습니다. 큐브를 목표 안에 놓은 상태가 1초 유지되면 정책을 멈추고 집게를 들어 올린 뒤 접힌 자세로 돌아옵니다(`--no-success-stop`, `--no-return-home`으로 끌 수 있음) |

`config/homography_lab410_20261208.json`은 2026-12-08에 측정한 큐브-터치 보정(`touch_h.json`) 사본입니다. 검사 당일에는 Step 4 보정을 다시 하는 것이 원칙입니다. 시간이 없을 때만 `cp config/homography_lab410_20261208.json homography.json`으로 대신 쓰고, 드라이런에서 큐브 좌표가 맞는지 먼저 확인하세요.

---

## ⚠️ 시작 전 절대 주의사항 (필독 2가지)

1. **Jetson에서 절대 `pip install opencv-python` 또는 `pip install torch`를 실행하지 마세요!**
   - Lab 410 Jetson에는 CSI 카메라용 **GStreamer 포함 시스템 OpenCV**와 **NVIDIA CUDA PyTorch 2.4**가 미리 설치되어 있습니다.
   - `pip`로 덮어쓰면 CSI 상단 카메라가 열리지 않게 됩니다.
2. **비상 정지 방법 (항상 기억하세요)**
   - 로봇이 예상과 다르게 움직이면 **즉시 터미널 1 (`arm_io_node.py`) 또는 터미널 2 (`jetson_runner.py`)에서 `Ctrl + C`**를 누르세요.
   - `arm_io_node.py`는 `Ctrl + C`를 받으면 **자동으로 모든 서보 토크를 해제(OFF)**하고 종료합니다.

---

## Step 0. GitHub에서 키트 받기 (Jetson 터미널)

```bash
cd ~
git clone -b donghun https://github.com/Jeonsubb/team14-embedded-rl.git
cd ~/team14-embedded-rl/jetson_kit
ls -la
```

이미 clone한 적이 있으면 최신 커밋만 받습니다.

```bash
cd ~/team14-embedded-rl
git pull
cd jetson_kit
```

**정상 출력 확인**: `JETSON_GUIDE.md`, `arm_io_node.py`, `jetson_runner.py`, `calibrate_arm_camera.py`, `config/`, `models/`가 보이면 성공입니다.

---

## Step 1. 환경 적용 & 원클릭 진단 (`check_jetson_env.py`)

### 1-1. 검출기 선택에 따른 터미널 환경 적용 (새 터미널을 열 때마다 실행)

- **방법 A — OpenCV 색상 검출 사용 (권장 · 추가 설치 0개 · 가장 빠르고 확실함)**:
  ```bash
  cd ~/team14-embedded-rl/jetson_kit
  source ~/ros2_base/install/setup.bash
  export PYTHONDONTWRITEBYTECODE=1
  ```
- **방법 B — YOLO 또는 Hybrid 검출 사용** (실습실 `week7/week9`에서 만든 `~/week7/.venv`가 있을 때):
  ```bash
  cd ~/team14-embedded-rl/jetson_kit
  source ~/ros2_base/install/setup.bash
  source ~/week7/.venv/bin/activate
  export PYTHONDONTWRITEBYTECODE=1
  ```
  *(만약 `~/week7/.venv`가 없는데 YOLO를 쓰고 싶다면, `week9` 공식 실습대로 시스템 OpenCV·NVIDIA torch를 보존하는 `--system-site-packages` venv를 만든 뒤 `pip install --no-deps ultralytics==8.3.253`만 설치하세요. 번거로우면 **방법 A OpenCV 모드**로 바로 진행해도 완벽하게 동작합니다!)*

### 1-2. 원클릭 환경 진단 실행

```bash
python3 check_jetson_env.py
```

**정상 출력 예시**:
```text
[PASS] NumPy: version 1.26.x
[PASS] PyYAML: version 6.0.x
[PASS] OpenCV: version 4.x.x (GStreamer=YES)
[PASS] ROS 2 (rclpy / sensor_msgs / std_srvs): import OK
[PASS] Feetech STS3215 SDK: vassar_feetech_servo_sdk import OK
[PASS] 시리얼 포트 /dev/ttyACM0: 존재 & 읽기/쓰기 권한 OK
[PASS] V4 48D 정책 추론 & 3중 관절 클램프: obs_dim=48, avg=0.5xx ms/step, wrist_roll=+1.62x rad ...
진단 완료: 필수 항목 모두 통과!
```

> **`/dev/ttyACM0` 권한 오류 시**: `sudo chmod 666 /dev/ttyACM0` (또는 조교에게 serial 권한 요청).

---

## Step 2. 서보 노드 실행 & 영점 확인 (토크 OFF 안전 상태)

이제 **터미널 2개**를 사용합니다 (`colcon build` 필요 없음!).

### 터미널 1 — 서보 드라이버 노드 실행 (항상 켜 둠)
```bash
cd ~/team14-embedded-rl/jetson_kit
source ~/ros2_base/install/setup.bash
python3 arm_io_node.py --joints config/joints.yaml
```
**정상 출력 확인**:
- `Publishing measured positions on /real/joint_states`
- `Servo torque is disabled on startup` ← **시작 시 자동으로 토크 OFF 상태이므로 안전합니다!**

### 터미널 2 — 토크 OFF 상태에서 관절 영점·방향 확인
새 터미널을 열고 아래를 실행합니다.
```bash
cd ~/team14-embedded-rl/jetson_kit
source ~/ros2_base/install/setup.bash
python3 check_zero_pose.py
```

**체크리스트 (손으로 로봇팔을 부드럽게 움직여 확인)**:
1. 6개 관절(`shoulder_pan ~ gripper`) 값이 실시간으로 부드럽게 바뀌는가?
2. **그리퍼를 닫고 열 때** `gripper` 값이 약 **`0.15 rad` (큐브를 문 상태) ↔ `0.65 rad` (열림)**으로 움직이는가? (화면 값은 시뮬 기준입니다. 실물 읽음값은 `+0.15 rad` 더 큽니다. `control.yaml`의 `real_minus_sim_rad` 참고)
3. **그리퍼 두 죠를 작업판과 수평으로 두었을 때** `wrist_roll` 값이 약 **`+1.62 rad` (`+93°`)** 근처인가? **음수가 나오면 카메라 선이 감긴 방향이므로 절대 토크를 켜지 마세요.**
4. 확인이 끝나면 `Ctrl + C`로 `check_zero_pose.py`를 종료합니다.

> **만약 특정 관절 영점이 크게 어긋나 있다면**: `nano config/joints.yaml`을 열어 해당 관절의 `zero_offset_rad`를 보정한 뒤 터미널 1(`arm_io_node.py`)을 재시작하세요. (단, 5점 큐브-터치 보정인 Step 4가 작은 베이스 이동/회전 오차는 자동으로 전부 상쇄해 줍니다!)

---

## Step 3. 상단 카메라 & 큐브 검출 확인 (토크 OFF)

실제 작업판 위에 **시험 당일 배정된 25 mm 큐브**를 놓고 카메라가 큐브를 안정적으로 잡는지 확인합니다.

### 3-1. OpenCV 색상 검출 확인 + 10초 HSV 슬라이더 튜닝 (가장 추천!)
```bash
cd ~/team14-embedded-rl/jetson_kit
source ~/ros2_base/install/setup.bash
python3 test_camera_and_detector.py --camera csi --detector opencv --tune-hsv --save-hsv config/hsv_active.yaml
```
- 화면 왼쪽에 컬러 영상, 오른쪽에 이진 마스크가 뜹니다.
- **슬라이더 6개(`H_low, H_high, S_low, S_high, V_low, V_high`)**를 움직여 **오직 큐브만 하얗고 깔끔하게 잡히고 배경은 검게 나오도록** 맞춥니다.
- 큐브를 작업 영역 구석구석 옮겨봐도 초록색 십자선(`DETECTED`)이 흔들리지 않고 따라오면:
  - 키보드 **`s` 키**를 눌러 `config/hsv_active.yaml`에 저장!
  - **`q` 키**로 종료합니다.

> **Lab 410 탑 카메라는 180° 뒤집어야 합니다.** 모든 스크립트의 `--flip-method` 기본값을 `2`로 바꿔 두었습니다. 화면이 거꾸로 보이면 `--flip-method 0`으로 시험해 보세요.
> **USB 웹캠이면**: `--camera 0`을 사용하세요.

### 3-2. (선택) YOLO / Hybrid 검출기도 시험해보고 싶다면
`~/week7/.venv`를 활성화한 상태에서 아래 명령으로 `vision_pose_best.pt`가 오늘 큐브를 잘 잡는지 10초 확인해볼 수 있습니다.
```bash
source ~/week7/.venv/bin/activate
# cube1 확인 (--yolo-class 0), 두 번째 색 큐브면 --yolo-class 1
python3 test_camera_and_detector.py --camera csi --detector yolo --yolo-class 0
# 또는 YOLO + OpenCV 하이브리드:
python3 test_camera_and_detector.py --camera csi --detector hybrid --yolo-class 0 --hsv-config config/hsv_active.yaml
```
- `DETECTED`와 `conf >= 0.70`으로 큐브가 아주 안정적으로 잡히면 Step 5~6에서 `--detector hybrid` 또는 `--detector yolo`를 쓰셔도 되고, 그렇지 않으면 방금 튜닝한 **`--detector opencv --hsv-config config/hsv_active.yaml`**을 쓰시면 됩니다!

---

## Step 4. 60초 5점 큐브-터치 동시 보정 (`calibrate_arm_camera.py`, 토크 OFF)

**가장 중요한 단계입니다!** 이 60초 보정 한 번으로:
- **상단 카메라가 기울어지거나 빨간 점 바로 위에 있지 않은 오차**
- **25 mm 큐브 높이로 인한 원근 시차**
- **로봇팔 베이스 자체가 작업판 기준 약간 이동하거나 축이 틀어진 오차**
를 **단 하나의 `homography.json` 파일(목표 중심 `goal_center_robot_xy` 포함)로 전부 동시에 상쇄**합니다!

터미널 2에서 아래를 실행합니다 (실행 시 자동으로 토크 OFF를 확인합니다):
```bash
cd ~/team14-embedded-rl/jetson_kit
source ~/ros2_base/install/setup.bash
python3 calibrate_arm_camera.py --camera csi --detector opencv --hsv-config config/hsv_active.yaml --out homography.json
```
*(수동 클릭만 쓰려면 `--detector manual`로 실행해도 동일합니다.)*

### 5개 지점 진행 방법 (화면 안내대로 5번 반복)
실제 25 mm 큐브를 아래 순서대로 5곳에 놓습니다:
1. **1/5**: 빨간 기준점 `(0.270, 0.000)` 위
2. **2/5**: 빨간 기준점에서 왼쪽 1칸 (`+Y`, `(0.270, +0.060)`)
3. **3/5**: 빨간 기준점에서 오른쪽 1칸 (`-Y`, `(0.270, -0.060)`)
4. **4/5**: 시작 영역 중앙 앞쪽 (`(0.300, 0.000)`)
5. **5/5**: **목표 사각형 정중앙 (`(0.390, 0.000)`)** ← *이 지점의 로봇 좌표가 `goal_center_robot_xy`로 자동 저장됩니다!*

각 지점마다 딱 2가지만 합니다:
- **[Step A]**: 로봇팔을 카메라 시야 밖으로 치우고 → 화면에서 큐브 윗면 중앙을 클릭(또는 노란 자동검출 원 확인) → 키보드 **`c`** 키!
- **[Step B]**: 큐브를 움직이지 않게 조심하면서 **손으로 그리퍼 두 죠의 맨 끝단이 작업판 바로 위(`1~4 mm`)·큐브 바닥 끝선과 딱 일치하도록 양옆을 감싸고** (`pitch ≈ 40~50°`, `roll ≈ +1.62`) → 키보드 **`r`** 키!
  - *(화면의 `Z`는 죠 끝보다 `~11 mm` 위 기준점 높이입니다. 1순위 기준은 눈으로 보는 물리 접촉이며, 2~5번째 지점에서 화면에 뜨는 `Z consistency delta`가 **초록색(`±3 mm` 이내)**으로 유지되는지 확인하면 5곳 모두 같은 깊이로 완벽하게 맞출 수 있습니다!)*

**완료 후 정상 출력 확인**:
```text
Saved homography.json
  goal_center_robot_xy = (39x.x, +x.x) mm
  Reprojection error   = mean 0.xx mm, max 1.xx mm
  Touch consistency    = Z [+10.x .. +12.x] mm (spread 1.x mm) | pitch [43.x .. 47.x] deg (spread 3.x deg)
  [PASS] 캘리브레이션 정밀도 및 5점 깊이 일관성 우수! Step 5 (드라이런)로 진행하세요.
```
> `max` 오차가 `3.5 mm`를 넘으면 큐브가 중간에 밀린 것이므로 한 번 더 보정하는 것을 권장합니다.
> *(참고: 간이 4점 체커보드 클릭 보정이 필요하면 `python3 calibrate_homography.py --camera csi --out homography.json` 사용)*

### 4-1. (10초 확인) 보정된 실시간 `(x, y) mm` 좌표 검증
```bash
python3 test_camera_and_detector.py --camera csi --detector opencv --hsv-config config/hsv_active.yaml --homography homography.json
```
- 큐브를 빨간 점에 놓았을 때 `xy ≈ (270, 0) mm`, 목표 정중앙에 놓았을 때 `xy ≈ (390, 0) mm` (±3 mm 이내)로 찍히면 **캘리브레이션 완벽 완료!** (`q`로 종료)
- 화면의 **분홍 사각형(`GOAL`)**이 목표 영역(한 변 50 mm)입니다. 빨간 점에서 위로 2칸 자리에 그려지면 정상입니다. 큐브를 이 사각형 안에 놓으면 성공입니다.

---

## Step 5. 토크 OFF 드라이런 (`--dry-run` — 최종 안전 점검)

로봇 토크를 켜기 전에, 실제 카메라 + ROS 2 + V4 48D 추론 루프가 **명령을 로봇에 보내지 않고** 정상 작동하는지 10초만 확인합니다.

```bash
cd ~/team14-embedded-rl/jetson_kit
source ~/ros2_base/install/setup.bash
python3 jetson_runner.py --dry-run --camera csi --detector opencv --hsv-config config/hsv_active.yaml --homography homography.json
```

**정상 출력 확인** (팔은 접힌 자세 그대로 둡니다):
```text
[CALIB] 작업판 회전 -3.99 deg (보정점 6개) -> 가상 shoulder_pan 보정 +3.99 deg, ...
[HOME] 시작 자세(시뮬 기준) [ 0.  -1.7  1.5  1.3  1.62  0.05] -> 접힌 자세
[PLAN] 준비 자세까지 straight 경로 4.7s | 큐브 구역 위 집게 최저 높이 63 mm
[GOAL] 목표 영역: 화면 중심 (351, 141) px, 한 변 50 mm (영상·--show 화면에 분홍 사각형으로 표시)
[DRY-RUN] 토크 OFF 안전 점검 모드 ...
[OBSERVE] 큐브 (302.1, +12.4) mm, 면적 250 px 확정
```
- `[HOME]`이 `접힌 자세`이고, `[OBSERVE]` 큐브 좌표가 실제 큐브 위치와 맞으면 됩니다. 드라이런은 팔을 움직이지 않으므로 이후 추론 줄의 `ee` 값은 접힌 자세 기준이라 의미가 없습니다.
- `[ABORT] ... 큐브를 안정적으로 찾지 못했습니다`가 나오면 HSV(Step 3)와 조명, 큐브가 작업 영역(`X 270~330`, `Y -60~+60 mm`) 안에 있는지 확인하세요.

---

## Step 6. 실물 로봇팔 구동 & 30초 평가 실행!

### 6-1. 서보 토크 ON (터미널 2)
손을 로봇팔에서 떼고 아래 명령으로 토크를 켭니다.
```bash
ros2 service call /robot/set_torque std_srvs/srv/SetBool "{data: true}"
```
`success=True`가 출력되며 현재 자세 그대로 힘이 들어갑니다. **토크를 켜기 전에 팔을 접은 시작 자세로 두세요.** `jetson_runner.py`는 토크가 켜진 그 자세를 시작 자세로 기억하고, 시험이 끝나면 그 자세로 돌아옵니다.

### 6-2. V4 RL 정책 실행 (원하는 검출기 1개 선택해 복붙!)

- **① OpenCV 모드 (권장 · 가장 빠르고 안정적)**:
  ```bash
  python3 jetson_runner.py --mode ros2 --camera csi --detector opencv --hsv-config config/hsv_active.yaml --homography homography.json --show
  ```
- **② Hybrid 모드 (YOLO + OpenCV 정밀 중심, `~/week7/.venv` 활성화 상태)**:
  ```bash
  python3 jetson_runner.py --mode ros2 --camera csi --detector hybrid --yolo-class 0 --hsv-config config/hsv_active.yaml --homography homography.json --show
  ```
- **③ YOLO 단독 모드 (`~/week7/.venv` 활성화 상태)**:
  ```bash
  python3 jetson_runner.py --mode ros2 --camera csi --detector yolo --yolo-class 0 --homography homography.json --show
  ```

### 6-3. 실행 순서
1. 팔이 접힌 자세이고 토크가 켜져 있는지, 큐브가 작업 영역(`X: 270~330 mm, Y: -60~+60 mm`) 안에 있는지 확인하고 **Enter 키**를 누르세요. (`--auto-start`를 붙이면 바로 시작)
2. `[OBSERVE]`: 팔을 접은 채로 큐브 위치를 확정합니다 (보통 0.5초 이내).
3. `[UNFOLD]`: 약 4~5초 동안 준비 자세로 팔을 폅니다.
4. `[START]`: RL 추론이 시작됩니다 (시뮬 기준 약 `8~10초`: 접근 → 집기 → 들어 올리기 → 목표 안착 → 놓기).
   - `[HOLD] 큐브를 쥐었습니다`: 옮기는 동안 손목이 큐브를 가려도, 놓을 때까지 큐브 위치를 집게 FK로 추적합니다 (영상에 하늘색 원, 화면 글자 `HOLD(FK)`).
   - `[HOLD] 해제 (턱이 열림 = 놓음)`이 목표 사각형 안에서 나오면 정상입니다. `턱이 끝까지 닫힘 = 큐브가 빠짐`이 나오면 옮기는 도중 큐브가 빠진 것이므로 영상을 확인하세요.
5. `[SUCCESS]`: 큐브를 목표 안에 놓고 1초가 지나면 정책을 멈춥니다. 성공하지 못하면 `--duration`(기본 30초)까지 계속합니다.
6. `[RETURN]`: 집게를 12 cm 높이로 들어 올린 뒤 처음의 접힌 자세로 돌아옵니다. 다음 시도는 큐브만 다시 놓고 같은 명령을 실행하면 됩니다.
7. 이상하게 움직이면 즉시 `Ctrl + C`를 누르세요. Ctrl + C로 멈추면 복귀 동작도 하지 않고 그 자리에 멈춥니다.

### 6-4. 시험 종료 후 안전한 토크 OFF
모든 시도가 끝나면 손으로 로봇팔이 툭 떨어지지 않게 살짝 받쳐준 뒤 토크를 끕니다:
```bash
ros2 service call /robot/set_torque std_srvs/srv/SetBool "{data: false}"
```
마지막으로 터미널 1(`arm_io_node.py`)에서도 `Ctrl + C`로 깔끔하게 종료합니다.

---

## Step 7. 결과 영상 & 텔레메트리 CSV 확인

매 실행마다 `logs/` 폴더에 **실시간 주석 영상(`.mp4`)**과 **20 Hz 텔레메트리 로그(`.csv`)**가 자동 저장됩니다!

```bash
ls -lh ~/team14-embedded-rl/jetson_kit/logs/
```
- `logs/trial_YYYYMMDD_HHMMSS.mp4`: 상단 카메라 실시간 영상 + `t`, 검출된 `cube_xy`, `ee_xyz`, `jaw` 오버레이, 목표 영역(분홍 `GOAL` 사각형), 쥔 큐브의 FK 위치(하늘색 원) (보고서·발표 증빙용!)
- `logs/trial_YYYYMMDD_HHMMSS.csv`: 매 스텝 시간, 단계(`observe`/`unfold`/`policy`/`return`), 검출 성공 여부와 면적, 위치 갱신에 쓴 검출인지(`det_used`), `cube_xy`, `ee_xyz`, 실제 관절각 `q0~q5`, 명령 관절각 `cmd0~cmd5`, 루프 지연 시간(`ms`), 큐브를 쥔 상태로 판단했는지(`hold`)

영상 바로 재생 (Jetson 모니터):
```bash
# 가장 최근 영상 확인
python3 -c "import glob, cv2; p=sorted(glob.glob('logs/trial_*.mp4'))[-1]; print('Playing:', p); c=cv2.VideoCapture(p); [cv2.imshow('Trial', f) or cv2.waitKey(50) for ok, f in iter(c.read, (False, None)) if ok]"
```

---

## 8. 현장 트러블슈팅 FAQ (실습실 비상 대응)

| 증상 | 원인 | 10초 해결법 |
|---|---|---|
| `카메라를 열 수 없습니다: 'csi'` | 이전 프로세스가 CSI를 점유했거나 `nvargus-daemon`이 멈춤 | `pkill -f test_camera; pkill -f jetson_runner` 후 재시도. 그래도 안 되면 `sudo systemctl restart nvargus-daemon` (권한 없을 시 조교 요청) |
| 카메라 영상이 `180°` 거꾸로 보임 | 카메라 마운트 방향 반전 | 기본값이 `--flip-method 2`입니다. 거꾸로 보이면 `--flip-method 0`으로 바꿔 보세요 |
| `top_camera_publisher`가 이미 실행 중이라 CSI 점유됨 | ROS 2 `/top_cam` 노드가 카메라를 잡고 있음 | 해당 노드를 끄거나, 우리 명령에서 `--camera /top_cam`으로 바로 구독! |
| `Permission denied: '/dev/ttyACM0'` | 시리얼 포트 권한 부족 | `sudo chmod 666 /dev/ttyACM0` (또는 포트 번호 확인: `ls /dev/ttyACM*` 후 `config/joints.yaml`의 `device:` 수정) |
| `ModuleNotFoundError: No module named 'rclpy'` | ROS 2 환경 미적용 | `source ~/ros2_base/install/setup.bash` 실행 |
| `ModuleNotFoundError: No module named 'ultralytics'` | YOLO 모드인데 `~/week7/.venv` 미활성화 | `source ~/week7/.venv/bin/activate` 실행, 또는 설치 필요 없는 `--detector opencv`로 즉시 전환 |
| OpenCV가 큐브 대신 바닥/배경을 잡음 | 현장 조명 변화 | Step 3-1 `--tune-hsv`로 10초 재튜닝 후 `s` 키 저장 (`--hsv-config config/hsv_active.yaml` 확인) |
| 로봇팔이 큐브보다 `5~10 mm` 한쪽으로 빗나감 | 로봇 베이스 틀어짐 또는 4점 평면 보정 시차 | 반드시 **Step 4 5점 큐브-터치 보정(`calibrate_arm_camera.py`)**을 다시 실행 (`max_err ≤ 3 mm` 확인) |
| `arm_io_node.py`에서 `허용 범위 초과` 로그 출력 | `config/joints.yaml`의 `limit_rad` 또는 `zero_offset_rad` 문제 | `check_zero_pose.py`로 해당 관절의 실제 측정값을 확인하고 `config/joints.yaml` 점검 |
| 토크 ON 후 `jetson_runner.py`가 안 움직임 | 큐브가 카메라에 아직 한 번도 검출되지 않음 (`cube=WAITING`) | 큐브가 작업 영역(`X: 180~460 mm, Y: -160~+160 mm`) 안에 있고 `test_camera_and_detector.py`에서 `DETECTED`가 뜨는지 확인 |
