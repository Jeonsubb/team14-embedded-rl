# Lab 410 Jetson 실물 로봇팔 실행 가이드 (V4 — 48D Pure NumPy RL)

## ★ 검사용 최종 실행 (2026-12-20 확정, 이 키트 = 최종 A 키트)

- 2026-12-20 Lab 410 실물 47회 중 42회 성공한 설정이다. 검사 4회 모두 이 키트와 아래 명령을 그대로 쓴다 (조교 답변 Q1).
- 12-20 저녁에 실행기에서 쓰지 않는 규칙을 모두 지웠다: 멈춤 탐색(94회 동안 한 번도 켜지지 않음), 먼 쪽 가장자리 회전 4.0°, 조준 보정, 중력 처짐 보정, 성공 판정 상자 줄이기, 루프 주기 hybrid·fixed. 12-20 시험 옵션(`--loop-dt real --edge-rot-far-max-deg 0`)이 이제 고정 동작이라 명령에서 뺀다. 이 두 옵션을 붙이면 `unrecognized arguments` 오류로 시작하지 않는다.
- 정책은 `models/actor_weights.npz`(hs_c)이다. `--weights` 옵션은 붙이지 않는다.
- 큐브는 YOLO가 찾고, YOLO 박스 안에서 HSV로 윗면 중심을 보정한다. 그래서 `config/hsv_active.yaml`이 꼭 있어야 한다(없으면 `[ABORT]`).

```bash
# 0) 키트 받기 (처음이면 git clone https://github.com/Jeonsubb/team14-embedded-rl.git)
cd ~/team14-embedded-rl && git pull
cd ~/team14-embedded-rl/jetson_kit_fold9

# 1) 카메라 보정 파일: 12-20 시험과 같이 12-08 측정값을 쓴다
cp config/homography_lab410_20261208.json homography.json

# 2) 터미널 1: 서보 노드 (끝날 때까지 켜 둔다)
source ~/ros2_base/install/setup.bash && python3 arm_io_node.py --joints config/joints.yaml

# 3) 터미널 2: 팔을 손으로 완전히 접은 뒤 토크 ON
source ~/ros2_base/install/setup.bash && source ~/week7/.venv/bin/activate
ros2 service call /robot/set_torque std_srvs/srv/SetBool "{data: true}"

# 4) 큐브 색(HSV) 저장: 그날 조명에서 한 번. 파란 큐브만 하얗게 맞춘 뒤 s 저장, q 종료
python3 test_camera_and_detector.py --camera csi --detector opencv --tune-hsv --save-hsv config/hsv_active.yaml

# 5) 실행: 회차마다 같은 명령. "[확인] ... Enter"가 뜨면 시작 신호에 맞춰 Enter
python3 jetson_runner.py --mode ros2 --camera csi --hsv-config config/hsv_active.yaml \
    --homography homography.json --show

# 6) 끝나면 팔을 손으로 받친 채 토크 OFF, 터미널 1은 Ctrl+C
ros2 service call /robot/set_torque std_srvs/srv/SetBool "{data: false}"
```

- 실행 화면에 `[VISION] YOLO + OpenCV` 줄이 나오는지 확인한다. `[OBSERVE] 큐브 (x, y) mm` 좌표가 시작 구역(x 270~330, y −60~+60 mm)을 크게 벗어나면 카메라나 작업판이 움직인 것이므로, 아래 Step 4의 5점 보정을 다시 한다.
- 이상하게 움직이면 터미널 2에서 바로 `Ctrl+C`를 누른다. `wrist_roll`에 음수를 명령하지 않는다. Jetson에서 `pip install opencv-python`·`pip install torch`를 실행하지 않는다.

---

> **이 문서만 위에서 아래로 명령어를 복사·붙여넣기하면**
> 키트 받기 → 환경 점검 → 서보 영점 확인 → 카메라/검출기 확인 → 60초 5점 보정 → 토크 OFF 드라이런 → 실물 로봇팔 구동 → 실행 영상/CSV 확인까지 한 번에 완료할 수 있습니다.
>
> - **학습된 정책**: V4 100% 순수 Scratch 비대칭 SAC (48D 실기 센서 Actor만 포함, `PyTorch / MuJoCo / SB3` 없이 NumPy만으로 `~0.5 ms/step` 실행)
> - **하드웨어 안전**: 차분한 서보 속도 (`[0.20, 0.20, 0.20, 0.28, 0.35, 0.48] rad/s`, 공식 `week10` 한계의 57~80%) + `wrist_roll ∈ [+1.04, +2.19]` 3중 클램프 (Lab 410 실측: 음수 roll은 손목 카메라 선을 감으므로 금지, `joints.yaml`도 `[0.05, 2.90]` 밖 명령을 거부) + `colcon build` 불필요 독립 서보 노드 내장!

> - **접힌 자세 시작 미리보기 fold7 (이 폴더, 2026-12-12 저녁 갱신, 실물 미시험)**: fold6에서 실행기의 관절 속도 제한 주기 한 가지만 바꿨습니다 (가중치·설정·성공 정지 판정·실행 명령은 fold6과 같음, v17 키트와 같은 패치). 실물 정책 루프는 약 16 Hz(60 ms)인데 실행기가 관절 속도 상한을 1/20초 기준으로 계산해서 실물 관절이 control.yaml 속도의 83%로만 움직였고, 접힌 자세에서 펴는 구간(어깨 1.5~1.9 rad)이 그만큼 느렸습니다. fold7 실행기(`--loop-dt hybrid`, 기본)는 큐브가 목표에서 50 mm 밖일 때 실제 루프 주기(50~75 ms로 자름)로 계산하고, 목표 근처(놓기)는 fold6과 같습니다. 속도 상한 값 자체는 그대로입니다. 실물 유사 하네스 공식 시드 성공 정지 중앙 20.9 → 18.4초(최대 26.3 → 24.5초), 먼 오른쪽 27 → 34/36, 무작위 192회 191 → 191입니다. 결과가 나쁘면 `--loop-dt fixed`(fold6과 완전히 같음)를 주면 됩니다. fold6 백업은 `emb_tp_v4_fold/kit_backups/fold6/`에 있습니다.
> - **접힌 자세 시작 미리보기 fold6 (2026-12-11 밤 갱신, 실물 미시험)**: fold5에서 정책 가중치를 v16 키트와 같은 증류 모델로 바꾸고, 실행기 성공 정지 판정을 v16과 같이 바꿨습니다 (`--stop-mode 2` 기본: 큐브 중심이 목표 중앙 16 mm 밖이면 정책이 물러나거나 턱이 3초 열려 있을 때 멈춤, `--stop-mode 1`이면 fold5와 같음; 실행 명령은 fold5와 같음). 시뮬 접힌 자세 격자 506 → 523/560 (밑면 넘침 31 → 14), 하네스 단단한·무른 접촉 80/80·80/80입니다. 결과가 나쁘면 `emb_tp_v4_fold/kit_backups/fold5/`로 돌아가면 됩니다.
> - **접힌 자세 시작 미리보기 fold5 (2026-12-11 늦은 밤 갱신, 실물 미시험)**: fold4에서 정책 가중치만 v15 키트와 같은 증류 모델로 바꿨습니다 (실행기·실행 명령은 fold4와 같음). 먼 오른쪽 가장자리에서 집게 중점을 큐브 쪽으로 맞추고, 헛손질 뒤 높이 상한에 걸려 멈추던 자세에서 큐브 위로 돌아오는 행동을 정책 안에 넣었습니다. 시뮬 접힌 자세 격자 493 → 506/560, 실물 유사 하네스 단단한 접촉 80 → 80/80, 무른 접촉 78 → 80/80입니다. fold4 백업은 `emb_tp_v4_fold/kit_backups/fold4/`에 있습니다. 자세한 평가는 `PREVIEW_README_ko.txt` 맨 위를 보세요.
> - **접힌 자세 시작 미리보기 fold4 (2026-12-11 밤 갱신, 실물 미시험)**: fold3에서 정책 가중치만 v14 키트와 같은 증류 모델로 바꿨습니다 (실행기·실행 명령은 fold3과 같음). 놓는 위치가 목표 중심에 더 가까워졌고, 시뮬 접힌 자세 격자 467 → 493/560, 실물 유사 하네스 단단한 접촉 79 → 80/80, 무른 접촉 74 → 78/80입니다. fold3 백업은 `emb_tp_v4_fold/kit_backups/fold3/`에 있습니다. 자세한 평가는 `PREVIEW_README_ko.txt` 맨 위를 보세요.
> - **접힌 자세 시작 미리보기 fold3 (2026-12-11 아침 갱신)**: fold2에서 실행기의 가장자리 회전 상한 하나만 바꿨습니다 (v13 키트와 같은 규칙). 큐브가 먼 쪽(정책 좌표 x ≥ 315 mm) 오른쪽 가장자리에 있을 때만 회전 상한을 2.58°에서 4.0°로 키웁니다 (`--edge-rot-far-max-deg`, 기본 4.011). 하네스 먼 오른쪽 12자리 x 5번에서 40 → 46/60, 시뮬 먼 오른쪽 끝 72회에서 36 → 42였고 나빠진 세트는 없었습니다. `--edge-rot-far-max-deg 0`을 붙이면 fold2와 똑같이 동작합니다. 실행 명령과 폴더(`~/team14-embedded-rl/jetson_kit_fold`)는 fold2와 같습니다.
> - **접힌 자세 시작 미리보기 fold2 (2026-12-11 갱신, 실물 미시험)**: fold1에서 실행기를 v12와 같이 고쳤습니다. ① 관절 상태 대기열을 1로 두어 항상 가장 최근 관절값을 씁니다 (fold1·v11은 약 0.5초 전 관절값을 봤음). 실물 유사 하네스에서 fold1은 성공 정지 중앙값 26~28초로 30초 제한에 걸렸고, fold2는 약 20초였습니다 (단단한 접촉 80회 55 → 74, 기본 접촉 80회 37 → 72). ② 멈춤 탐색 (v12와 같음). ③ 중력 처짐 보정 옵션 `--sag-comp`도 넣었지만 기본은 끔입니다 (실물 처짐이 예측보다 작으면 집게가 충분히 내려가지 못해 크게 나빠지므로, 새 실물 기록으로 처짐을 다시 재기 전에는 켜지 마세요). `--js-queue-depth 10 --stall-explore-s 0`을 붙이면 fold1과 똑같습니다. fold1과 같은 점은 다음과 같습니다. `[UNFOLD]`가 없고 시작 신호 직후부터 정책이 접힌 자세에서 직접 팔을 폅니다 (조교 답변 Q1·Q2: 정성평가가 가장 좋은 방식). 모델은 v11과 같은 zpp7 150k이고, 관절 범위를 접힌 자세까지 넓힌 `config/control.yaml`, 원래 범위의 관측 정규화(`models/manifest.json`의 `obs_norm`), IK 보강(`kinematics.py`), 로봇 바로 앞 최저 높이(`ee_near_base`)로 동작합니다. 실행 명령은 아래 v11과 같고, `[UNFOLD]` 대신 `[UNFOLD] 생략` 줄이 나옵니다. 자세한 평가와 주의 사항은 `PREVIEW_README_ko.txt` 맨 위를 보세요. 실물에서 v11보다 나쁘면 v11 키트를 쓰세요. 이 키트는 v11(`~/emb_tp_v4_pos_preview`)과 따로 `~/team14-embedded-rl/jetson_kit_fold` 폴더에 풀리므로 둘을 함께 둘 수 있습니다. 같은 날 v11 폴더에서 Step 4 보정을 이미 했다면 `cp ~/emb_tp_v4_pos_preview/homography.json ~/team14-embedded-rl/jetson_kit_fold/`로 보정 파일을 가져와 쓰면 됩니다 (관절 영점 `config/joints.yaml`은 v11과 같음).
> - **v11 (조교 답변 12-10 반영, 모델은 v10과 같음)**: ① 가장자리 큐브 보정(`[EDGE]`)이 준비 자세와 펴는 경로를 바꾸지 않습니다. v10까지는 큐브가 오른쪽 가장자리에 있으면 펴기 끝 자세의 `shoulder_pan`이 최대 2.58° 달랐는데, 조교 답변 Q1("탐지한 큐브 위치에 따라 준비 자세나 경로를 바꾸면 부정행위")에 따라 이제 펴기는 항상 같은 경로로 하고, 회전은 펴기가 끝난 뒤 정책 좌표 변환으로만 적용합니다. ② 정책 동안의 HSV 탐색도 항상 가장 최근 YOLO 박스 안으로 제한합니다 (조교 답변 Q8, v10의 `--yolo-track`이 기본 동작이 됨). ③ `--success-shrink-mm` 옵션을 추가했습니다 (성공 정지 판정용 목표 상자를 줄임, 기본 0 = 꺼짐, 아래 "성공하면 정책을 멈추는 이유" 참고).
> - **v10 (성공 뒤까지 학습한 모델 + 시작 신호 기준 30초)**: 정책 가중치를 바꿨습니다 (실행기의 탐지 흐름은 v9와 같음). 새 모델은 놓는 동안 집게를 다시 닫거나 큐브를 밀면 감점하고, 성공한 뒤에도 회차를 12초 더 이어 가며 큐브를 건드리지 않고 목표 안에 두도록 학습했습니다. 그래서 성공 뒤 정지 없이 30초를 채워도 대부분 큐브를 다시 집지 않습니다. 실물 구동에서 정책은 이제 `[UNFOLD]`가 끝난 뒤 30초가 아니라 **Enter(시작 신호)부터 30초**가 되면 멈춥니다.
> - **v9 (YOLO 처음 탐지)**: 과제 공지("처음 객체 탐지를 OpenCV만으로 하면 안 됨, YOLO 탐지 + OpenCV 전처리·후처리는 가능")에 따라, 실행기는 **처음 큐브 위치를 항상 YOLO로 찾고** YOLO 박스 안에서만 HSV로 중심을 보정합니다. YOLO를 불러오지 못하면 실행하지 않으므로, 실물 구동 전에 반드시 `source ~/week7/.venv/bin/activate`를 실행하세요.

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

## 정책과 실행기의 역할 구분 (규정 확인·질의응답용)

과제 안내문은 "모든 Task는 RL을 사용함"이고, 검사 때 "정책 로딩 → 추론 → 로봇 명령 연결"과 RL 사용을 확인합니다. 아래처럼 큐브를 다루는 결정은 모두 정책이 하고, 실행기는 관측과 안전 제한, 정책 시작 전·성공 후의 자세 이동만 합니다.

| 구간 | 누가 결정하나 | 내용 |
|---|---|---|
| `[OBSERVE]` | 실행기 (관측) | 접힌 자세에서 카메라로 큐브 위치 확정. 팔은 움직이지 않음 |
| `[EDGE]` | 실행기 (관측 좌표 변환, **학습 환경과 공통**) | 큐브가 오른쪽(-y) 가장자리(정책 좌표 y < -40 mm)에 있을 때만, 작업판 회전 보정(`[CALIB]`)과 같은 방식으로 장면을 어깨 회전축 중심으로 최대 2.58° 더 돌려 정책 좌표를 만듦. **v11부터 회전각만 `[OBSERVE]` 직후에 정하고, 실제 적용은 `[UNFOLD]`가 끝난 뒤 좌표 변환으로만 함** (준비 자세·펴는 경로는 큐브 위치와 상관없이 같음). 큐브·목표의 실제 위치는 그대로이고, 정책에 보이는 좌표와 `shoulder_pan` 기준만 바뀌며, 정책 명령은 실제 좌표로 되돌려 보냄. 학습 환경도 같은 변환을 씀 (조교 답변 Q11: 학습과 실물에 같은 변환이면 허용). **끄지 않음** (`--edge-rot-max-deg 0`은 시험용) |
| `[UNFOLD]` | 실행기 (고정 경로) | 접힌 시작 자세 → 정책을 학습한 시작 자세(시뮬 `ready_rad`). **큐브 위치와 상관없이 늘 같은 경로·같은 끝 자세**이고 큐브에 닿지 않음 (집게 최저 높이를 미리 검사). 정책의 관절 한계(`shoulder_lift ≥ -0.75`, `wrist_flex ≤ 0.45`)가 접힌 자세를 포함하지 않아 정책이 직접 펼 수는 없음. 조교 답변 Q1(12-10): 시작 신호 뒤 고정 경로로 펴는 것은 허용, 탐지·펴기 시간도 30초에 포함, 탐지한 큐브 위치에 따라 준비 자세나 경로를 바꾸면 부정행위. v10까지는 `[EDGE]` 보정이 걸리면 끝 자세의 `shoulder_pan`이 최대 2.58° 달랐으므로 v11에서 고침 |
| `[START]`~`[SUCCESS]` | **정책 신경망 하나** (20 Hz) | 접근, 집기, 들어 올리기, 운반, 내려놓기, 놓기까지 모든 관절·집게 명령 |
| 위 구간의 관측 | 실행기 (관측) | 처음 큐브 위치는 YOLO로 탐지하고 YOLO 박스 안에서 HSV로 중심 보정(접힌 자세). 정책 동안에도 YOLO가 계속 큐브 박스를 찾고, **가장 최근 YOLO 박스 안에서만** HSV로 위치를 갱신 (조교 답변 Q8: HSV는 YOLO 박스 안으로 제한, 주기적으로 YOLO를 돌리고 최근 박스 안에서 HSV를 쓰는 것은 허용. v11부터 기본 동작). 쥔 동안 집게 FK로 큐브 위치 계산 (손목이 큐브를 가리기 때문). 턱이 열리기 시작하면 그 자리에 큐브 위치를 고정. 정책 입력만 만들고 명령은 바꾸지 않음 |
| 위 구간의 행동 범위 | 실행기 (제한, **학습 환경과 공통**) | 관절 속도·범위 제한, `wrist_roll` 양수 구간 제한, EE 작업 공간(높이 9.5~90 mm), 쥔 동안 집게를 실제 턱 각도보다 0.09 rad 넘게 조이지 않음(서보 과부하 방지). v8·v10 모델은 높이 90 mm와 집게 0.09 rad 범위를 학습 환경에도 똑같이 넣고, 범위를 넘으면 감점하도록 학습했으므로 학습과 실물의 행동 범위가 같음. 그래서 `--ee-z-max-mm 0`, `--no-grip-cap`은 시험용이고 검사 때는 쓰지 않음. 언제 쥐고 놓을지는 바꾸지 않음 |
| `[SUCCESS]` 이후 | 실행기 (정지·복귀) | 정책이 큐브를 놓고 집게를 연 상태가 1초 유지되면 정책을 멈추고, 집게를 위로 빼낸 뒤 접힌 자세로 복귀 = 다음 회차 준비. 큐브에는 닿지 않음. `--no-return-home`으로 끔 |

성공하면 정책을 멈추는 이유: 놓은 뒤 집게가 큐브 위에 머무는 동안 위 카메라가 큐브를 가려(실물 075512도 면적 30% 미만) 큐브 위치를 갱신할 수 없습니다. v9까지의 모델은 성공 뒤를 학습하지 않아서, 계속 돌리면 큐브를 다시 집으러 갔습니다(하네스 40회 중 6~19회 성공). v10 모델은 성공 뒤 12초까지 큐브를 건드리지 않도록 학습해서, `--no-success-stop`으로 30초를 채워도 하네스 40회 중 23회, 시뮬 현실 조건 240회 중 203회 성공합니다. 다만 기본 동작(성공하면 멈춤)이 하네스 37/40, 시뮬 218/240으로 더 좋고, 조교 답변 Q5·Q6에서 놓은 뒤 1초에 멈추는 것과 자동 복귀가 허용되었으므로 기본 동작을 씁니다 (v11 실행기·v11 학습 조건에서도 하네스 37/40, 시뮬 현실 조건 215/240).

성공 판정을 밑면 기준으로 좁히지 않는 이유 (조교 답변 Q5: 큐브 밑면 전체가 목표 안이어야 함): 실행기는 큐브의 회전(yaw)을 모르므로, 정지 판정은 큐브 중심이 목표 상자(±25 mm) 안인지로 합니다. `--success-shrink-mm 12.5`를 주면 중심이 ±12.5 mm 안일 때만 멈추고, 그 밖이면 정책을 이어 가게 할 수 있습니다. 시뮬에서 참값 위치로 판정하면 240회 중 215 → 223회로 좋아졌지만, 놓을 때 큐브 위치를 집게 FK로 추정하는 하네스에서는 추정이 약 2 mm 어긋나 이미 성공한 큐브를 정책이 다시 건드린 경우가 생겨 37 → 36/40이 되었고, 10 mm는 시뮬·하네스 모두 기본값과 같았습니다. 그래서 기본값은 0(꺼짐)으로 둡니다.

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
cd ~/team14-embedded-rl/jetson_kit_fold
ls -la
```

이미 clone한 적이 있으면 최신 커밋만 받습니다.

```bash
cd ~/team14-embedded-rl
git pull
cd jetson_kit_fold
```

**정상 출력 확인**: `JETSON_GUIDE.md`, `arm_io_node.py`, `jetson_runner.py`, `calibrate_arm_camera.py`, `config/`, `models/`가 보이면 성공입니다.

같은 저장소의 `jetson_kit`(준비 자세 시작 키트)에서 이미 Step 3·4를 했다면, 보정 파일을 복사해서 쓸 수 있습니다. 두 키트의 관절 영점 `config/joints.yaml`이 같기 때문입니다.

```bash
cp ~/team14-embedded-rl/jetson_kit/homography.json ~/team14-embedded-rl/jetson_kit_fold/
cp ~/team14-embedded-rl/jetson_kit/config/hsv_active.yaml ~/team14-embedded-rl/jetson_kit_fold/config/
```

---

## Step 1. 환경 적용 & 원클릭 진단 (`check_jetson_env.py`)

### 1-1. 검출기 선택에 따른 터미널 환경 적용 (새 터미널을 열 때마다 실행)

- **방법 A — YOLO 환경 (실물 구동·드라이런에 필수)**: 실습실 `week7/week9`에서 만든 `~/week7/.venv`를 씁니다. v9 실행기는 처음 큐브 탐지를 YOLO로 하므로, 이 환경이 아니면 `[ABORT] YOLO를 불러오지 못했습니다`를 출력하고 실행하지 않습니다.
  ```bash
  cd ~/team14-embedded-rl/jetson_kit_fold
  source ~/ros2_base/install/setup.bash
  source ~/week7/.venv/bin/activate
  export PYTHONDONTWRITEBYTECODE=1
  ```
  *(만약 `~/week7/.venv`가 없으면, `week9` 공식 실습대로 시스템 OpenCV·NVIDIA torch를 보존하는 `--system-site-packages` venv를 만든 뒤 `pip install --no-deps ultralytics==8.3.253`만 설치하세요.)*
- **방법 B — YOLO 없이 (HSV 튜닝·보정 같은 점검 단계에서만)**:
  ```bash
  cd ~/team14-embedded-rl/jetson_kit_fold
  source ~/ros2_base/install/setup.bash
  export PYTHONDONTWRITEBYTECODE=1
  ```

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
cd ~/team14-embedded-rl/jetson_kit_fold
source ~/ros2_base/install/setup.bash
python3 arm_io_node.py --joints config/joints.yaml
```
**정상 출력 확인**:
- `Publishing measured positions on /real/joint_states`
- `Servo torque is disabled on startup` ← **시작 시 자동으로 토크 OFF 상태이므로 안전합니다!**

### 터미널 2 — 토크 OFF 상태에서 관절 영점·방향 확인
새 터미널을 열고 아래를 실행합니다.
```bash
cd ~/team14-embedded-rl/jetson_kit_fold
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
cd ~/team14-embedded-rl/jetson_kit_fold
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

### 3-2. (필수) YOLO가 오늘 큐브를 잡는지 확인
v9 실행기는 처음 큐브 위치를 YOLO로 찾습니다. `~/week7/.venv`를 활성화한 상태에서 아래 명령으로 `vision_pose_best.pt`가 오늘 큐브를 잘 잡는지 10초 확인하세요. 파란 큐브는 `cube2`(`--yolo-class 1`)입니다.
```bash
source ~/week7/.venv/bin/activate
# cube1 확인 (--yolo-class 0), 두 번째 색 큐브면 --yolo-class 1
python3 test_camera_and_detector.py --camera csi --detector yolo --yolo-class 0
# 또는 YOLO + OpenCV 하이브리드:
python3 test_camera_and_detector.py --camera csi --detector hybrid --yolo-class 0 --hsv-config config/hsv_active.yaml
```
- 시작 구역의 큐브가 `DETECTED`, 신뢰도 `0.5` 이상으로 꾸준히 잡히면 됩니다. 실행기는 신뢰도 0.5 이상인 YOLO 박스만 처음 탐지로 인정합니다.
- Step 5~6 명령의 `--detector opencv`는 그대로 둡니다. 이 옵션은 "YOLO 박스 안에서 HSV로 큐브 윗면 중심을 보정한다"는 뜻이고, 큐브를 찾는 것은 처음 탐지와 정책 동안 모두 옵션과 관계없이 YOLO가 합니다 (v11부터 정책 동안의 HSV도 최근 YOLO 박스 안에서만 찾음).

---

## Step 4. 60초 5점 큐브-터치 동시 보정 (`calibrate_arm_camera.py`, 토크 OFF)

**가장 중요한 단계입니다!** 이 60초 보정 한 번으로:
- **상단 카메라가 기울어지거나 빨간 점 바로 위에 있지 않은 오차**
- **25 mm 큐브 높이로 인한 원근 시차**
- **로봇팔 베이스 자체가 작업판 기준 약간 이동하거나 축이 틀어진 오차**
를 **단 하나의 `homography.json` 파일(목표 중심 `goal_center_robot_xy` 포함)로 전부 동시에 상쇄**합니다!

터미널 2에서 아래를 실행합니다 (실행 시 자동으로 토크 OFF를 확인합니다):
```bash
cd ~/team14-embedded-rl/jetson_kit_fold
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
cd ~/team14-embedded-rl/jetson_kit_fold
source ~/ros2_base/install/setup.bash
source ~/week7/.venv/bin/activate
python3 jetson_runner.py --dry-run --camera csi --detector opencv --hsv-config config/hsv_active.yaml --homography homography.json
```

**정상 출력 확인** (팔은 접힌 자세 그대로 둡니다):
```text
[CALIB] 작업판 회전 -3.99 deg (보정점 6개) -> 가상 shoulder_pan 보정 +3.99 deg, ...
[CALIB] 정책 EE 명령 높이 상한: 90 mm
[HOME] 시작 자세(시뮬 기준) [ 0.  -1.7  1.5  1.3  1.62  0.05] -> 접힌 자세
[PLAN] 준비 자세까지 straight 경로 4.7s | 큐브 구역 위 집게 최저 높이 63 mm
[GOAL] 목표 영역: 화면 중심 (351, 141) px, 한 변 50 mm (영상·--show 화면에 분홍 사각형으로 표시)
[YOLO] vision_pose_best.pt 준비 완료 (클래스 {0: 'cube1', 1: 'cube2', 2: 'tip'}). 처음 큐브 탐지는 YOLO로 하고, YOLO 박스 안에서만 HSV로 중심을 보정합니다.
[DRY-RUN] 토크 OFF 안전 점검 모드 ...
[OBSERVE] 팔을 접은 채로 YOLO로 큐브를 찾습니다 ...
[YOLO] cube2 (신뢰도 0.85) 탐지, 박스 안 HSV로 중심 보정 (YOLO 박스 중심과 0.9 mm 차이)
[OBSERVE] 큐브 (302.1, +12.4) mm, 면적 250 px 확정 (YOLO 탐지 + 박스 안 HSV 보정)
```
(위 수치는 예시입니다.)
- 큐브를 오른쪽(-y) 끝에 두면 `[OBSERVE]` 다음 줄에 `[EDGE] 큐브가 오른쪽 가장자리에 있어 정책 좌표를 +x.xx deg 돌립니다 (준비 자세·펴기 경로는 그대로): ...`가 나옵니다 (v11부터 `[UNFOLD]` 다음에 나옴). 가운데·왼쪽 큐브에서는 나오지 않습니다.
- `[HOME]`이 `접힌 자세`이고, `[OBSERVE]` 큐브 좌표가 실제 큐브 위치와 맞으면 됩니다. 드라이런은 팔을 움직이지 않으므로 이후 추론 줄의 `ee` 값은 접힌 자세 기준이라 의미가 없습니다.
- `[ABORT] ... 큐브를 안정적으로 찾지 못했습니다`가 나오면 YOLO 신뢰도(Step 3-2)와 조명, 큐브가 시작 구역(`X 270~330`, `Y -60~+60 mm`) 안에 있는지 확인하세요.
- `[ABORT] YOLO를 불러오지 못했습니다`가 나오면 `~/week7/.venv`를 활성화하지 않은 것입니다 (Step 1-1 방법 A).
- `[YOLO] ... 박스 안에서 HSV 중심을 찾지 못해 YOLO 박스 중심을 씁니다`가 나오면 YOLO는 큐브를 찾았지만 HSV가 박스 안에서 색을 못 찾은 것입니다. 그대로 진행되지만, 다음 시도 전에 Step 3-1 HSV와 조명을 확인하세요.
- 파란 큐브는 YOLO에서 `cube2`로 나옵니다. 흰 상자 안의 빨간 큐브(`cube1`)는 시작 구역 밖이므로 무시합니다.

---

## Step 6. 실물 로봇팔 구동 & 30초 평가 실행!

### 6-1. 서보 토크 ON (터미널 2)
손을 로봇팔에서 떼고 아래 명령으로 토크를 켭니다.
```bash
ros2 service call /robot/set_torque std_srvs/srv/SetBool "{data: true}"
```
`success=True`가 출력되며 현재 자세 그대로 힘이 들어갑니다. **토크를 켜기 전에 팔을 접은 시작 자세로 두세요.** `jetson_runner.py`는 토크가 켜진 그 자세를 시작 자세로 기억하고, 시험이 끝나면 그 자세로 돌아옵니다.

### 6-2. V4 RL 정책 실행 (원하는 검출기 1개 선택해 복붙!)

- **① 검사용 (YOLO 처음 탐지 + HSV 추적, 방법 A 환경)**:
  ```bash
  python3 jetson_runner.py --mode ros2 --camera csi --detector opencv --hsv-config config/hsv_active.yaml --homography homography.json --show
  ```
  - 처음 큐브 위치는 YOLO가 찾습니다. YOLO 박스 안에서만 HSV로 큐브 윗면 중심을 보정하고(OpenCV 후처리), 정책 동안에도 YOLO가 계속 큐브 박스를 찾고 가장 최근 박스 안에서만 HSV로 위치를 갱신합니다. 쥔 동안에는 집게 FK로 위치를 계산합니다.
  - YOLO를 불러오는 데 Jetson에서 10~20초가 걸립니다. 이 시간은 `[확인] ... Enter` 안내가 나오기 전이므로 30초 시간에 들어가지 않습니다. 안내가 나온 뒤 시작 신호에 맞춰 Enter를 누르세요 (`--auto-start`는 쓰지 마세요).
  - (v11) 정책 동안의 YOLO 추적은 이제 기본 동작이라 `--yolo-track`은 붙여도 달라지는 것이 없습니다 (조교 답변 Q8: HSV는 YOLO 박스 안으로 제한). YOLO는 별도 스레드에서 돌고 20 Hz 제어 루프를 막지 않으며, 0.5초보다 오래된 박스는 쓰지 않습니다 (그동안은 위치를 갱신하지 않음). Jetson에서의 YOLO 추론 속도는 아직 시험하지 않았으므로, 첫 구동 때 `[START] ... + YOLO 추적` 줄이 나오는지와 `det=1/1` 비율을 확인하세요.
  - `--yolo-check`는 v9부터 기본 동작이라 붙여도 달라지는 것이 없습니다. `--no-yolo`(HSV만으로 처음 탐지)는 점검용이며, 과제 공지에 어긋나므로 검사 때는 쓰지 않습니다.
- 아래 ②·③은 정책 동안에도 매 프레임 YOLO를 돌리는 모드입니다. 실물에서 시험하지 않았고, YOLO 추론 시간 때문에 20 Hz 루프가 느려질 수 있어 검사용으로 권하지 않습니다.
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
2. `[OBSERVE]`: 팔을 접은 채로 YOLO가 큐브를 찾고, YOLO 박스 안에서 HSV로 중심을 보정해 위치를 확정합니다 (연속 8장이 4 mm 안에서 같아야 확정). 이어서 `[YOLO] cube2 (신뢰도 ...) 탐지, 박스 안 HSV로 중심 보정` 줄과 `[OBSERVE] ... 확정 (YOLO 탐지 + 박스 안 HSV 보정)` 줄이 나옵니다.
   - `[OBSERVE] ... (YOLO 박스 중심)`이 나오면 HSV가 박스 안에서 색을 찾지 못해 YOLO 박스 중심을 쓴 것입니다. 그대로 진행해도 되지만, 다음 시도 전에 조명과 HSV를 확인하세요.
   - 큐브가 오른쪽(-y) 가장자리에 있으면 `[UNFOLD]`가 끝난 뒤 `[EDGE] ... 정책 좌표를 +x.xx deg 돌립니다 (준비 자세·펴기 경로는 그대로)` 줄이 나옵니다. 이 위치의 큐브 위에서 정책이 머뭇거리는 일이 잦아, 학습과 실물 모두 정책에는 큐브가 덜 가장자리에 있는 것처럼 보여 줍니다 (학습 환경도 같은 변환을 넣어 학습함). 팔은 다른 큐브 위치와 똑같은 준비 자세까지 펴고, 정책이 보는 `shoulder_pan` 값만 그 각도만큼 작아집니다.
3. `[UNFOLD]`: 약 4~5초 동안 준비 자세로 팔을 폅니다.
4. `[START]`: RL 추론이 시작됩니다 (시뮬 기준 약 `8~10초`: 접근 → 집기 → 들어 올리기 → 목표 안착 → 놓기).
   - `[HOLD] 큐브를 쥐었습니다`: 옮기는 동안 손목이 큐브를 가려도, 놓을 때까지 큐브 위치를 집게 FK로 추적합니다 (영상에 하늘색 원, 화면 글자 `HOLD(FK)`).
   - `[HOLD] 해제 (턱이 열림 = 놓음)`이 목표 사각형 안에서 나오면 정상입니다. `턱이 끝까지 닫힘 = 큐브가 빠짐`이 나오면 옮기는 도중 큐브가 빠진 것이므로 영상을 확인하세요.
   - 쥔 동안에는 집게를 실제 턱 각도보다 0.09 rad 넘게 더 조이라고 명령하지 않습니다. 12-08 시험에서 45° 돌아간 큐브를 모서리로 물었을 때 턱이 0.22 rad에서 멈춘 채 계속 조였고, 그동안 팔 전체가 7초 멈췄습니다(집게 서보 과부하 추정). 그래도 팔이 멈추면 **터미널 1에 `관절 목표 쓰기 실패` 로그가 있는지** 확인해 주세요.
5. `[SUCCESS]`: 큐브를 목표 안에 놓고 집게를 연 상태가 1초 유지되면 정책을 멈춥니다 (조교 답변 Q5·Q6: 놓은 뒤 1초에 멈추고 자동 복귀해도 됨. 성공은 집게가 완전히 놓고 큐브 밑면 전체가 목표 안에 2초 이상 있어야 함). 규정의 "2초 유지"는 큐브 상태 조건이므로, 이어지는 `[RETURN]`에서 집게가 위로 빠지는 동안 큐브가 그대로 있으면 채워집니다. 줄 끝의 `시작부터 Ys`가 28초 이하이면 30초 안에 2초 유지까지 끝납니다. 성공하지 못하면 시작 신호(Enter)부터 `--duration`(기본 30초)이 될 때까지 계속합니다 (v10부터; v9까지는 `[UNFOLD]`가 끝난 뒤부터 30초였음). 드라이런은 예전처럼 정책 시작부터 최대 10초입니다.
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
ls -lh ~/team14-embedded-rl/jetson_kit_fold/logs/
```
- `logs/trial_YYYYMMDD_HHMMSS.mp4`: 상단 카메라 실시간 영상 + `t`, 검출된 `cube_xy`, `ee_xyz`, `jaw` 오버레이, 목표 영역(분홍 `GOAL` 사각형), 쥔 큐브의 FK 위치(하늘색 원) (보고서·발표 증빙용!)
- `logs/trial_YYYYMMDD_HHMMSS.csv`: 매 스텝 시간, 단계(`observe`/`yolo`/`unfold`/`policy`/`return`; `yolo` 단계 프레임에는 영상에 YOLO 상자가 노란색(채택)·회색(무시)으로 그려짐), 검출 성공 여부와 면적, 위치 갱신에 쓴 검출인지(`det_used`), `cube_xy`, `ee_xyz`, 실제 관절각 `q0~q5`, 명령 관절각 `cmd0~cmd5`, 루프 지연 시간(`ms`), 큐브를 쥔 상태로 판단했는지(`hold`)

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
| `[ABORT] YOLO를 불러오지 못했습니다` 또는 `No module named 'ultralytics'` | `~/week7/.venv` 미활성화 | `source ~/week7/.venv/bin/activate` 실행. v9 실행기는 과제 공지에 따라 YOLO 없이 실행하지 않습니다 |
| 큐브를 쥔 채 팔 전체가 몇 초 동안 멈춤 | 비스듬한 큐브를 모서리로 물어 집게 서보에 무리가 감 (추정) | 터미널 1에 `관절 목표 쓰기 실패`가 찍혔는지 확인해 알려 주세요. 다음 시도는 그대로 진행 가능 |
| OpenCV가 큐브 대신 바닥/배경을 잡음 | 현장 조명 변화 | Step 3-1 `--tune-hsv`로 10초 재튜닝 후 `s` 키 저장 (`--hsv-config config/hsv_active.yaml` 확인) |
| 로봇팔이 큐브보다 `5~10 mm` 한쪽으로 빗나감 | 로봇 베이스 틀어짐 또는 4점 평면 보정 시차 | 반드시 **Step 4 5점 큐브-터치 보정(`calibrate_arm_camera.py`)**을 다시 실행 (`max_err ≤ 3 mm` 확인) |
| `arm_io_node.py`에서 `허용 범위 초과` 로그 출력 | `config/joints.yaml`의 `limit_rad` 또는 `zero_offset_rad` 문제 | `check_zero_pose.py`로 해당 관절의 실제 측정값을 확인하고 `config/joints.yaml` 점검 |
| 토크 ON 후 `jetson_runner.py`가 안 움직임 | 큐브가 카메라에 아직 한 번도 검출되지 않음 (`cube=WAITING`) | 큐브가 작업 영역(`X: 180~460 mm, Y: -160~+160 mm`) 안에 있고 `test_camera_and_detector.py`에서 `DETECTED`가 뜨는지 확인 |
