# Lab 410 실물 환경 데이터 & YOLO 실습 아카이브 (`data/`)

410호 실습실(SO-101 + 상단 CSI 카메라 + 파란 큐브 `cube2`, 25 mm)에서 직접 수집한 환경 측정 코드·실측 데이터와, 과제 필수 요건(YOLO 활용)을 충족하기 위한 Week 9 YOLO 실습 자료를 정리한 폴더입니다.

> 저장소 용량 규칙(`.gitignore`: `*.zip`, `*.pt`, `runs/` 제외)에 따라 대용량 원본 아카이브 2건은 구글 드라이브로 공유하고, 이 폴더에는 수집 스크립트와 안내 문서만 보관합니다.

---

## 1. 파일 및 다운로드 링크

| 항목 | 위치 / 링크 | 용량 | 포함 내용 |
|---|---|---:|---|
| 환경 측정 수집 코드 | [`collect_lab410.py`](./collect_lab410.py) | 56 KB | 410호 Jetson에서 CSI 카메라·ROS2 관절을 읽어 캘리브레이션, 6축 한계, 기준 자세, 서보 응답, 조명·가림 데이터를 일괄 수집하는 스크립트 |
| **Lab 410 실물 환경 측정 데이터** (`lab410_shared_data.zip`) | [Google Drive 다운로드](https://drive.google.com/file/d/1TQDe_eCD1Sf4dykE5Rs-7PBbEmjdEQHS/view?usp=sharing) | ~206 MB | `calibration/`(`board_h.json`, `touch_h.json`, `hsv_run1~2.yaml`), `robot_measurements/`(6축 안전 한계, 기준 자세 5종, `±0.05 rad` 미세 서보 응답 시계열 및 영상), `images_1080p/`(빈 보드·정적 9위치·측면 조명 `r1~r12`·6점 터치), `videos_occlusion/`(중앙·목표 가림 6초 영상 8편), `summary_metrics.json`, 상세 `README.md` |
| **Week 9 YOLO 데이터셋 및 실습 파일** (`w9.zip`) | [Google Drive 다운로드](https://drive.google.com/file/d/15hSZNMDeCzpL6xFqpifJNgo6eCYeAlGz/view?usp=sharing) | ~66 MB | `.venv`/`build` 캐시를 제외한 Week 9 실습 전체: `datasets/`(547개 이미지·라벨), `runs/`(학습 곡선·검증 예측·`best.pt`/`last.pt`), `yolo11n-pose.pt`, `week07_vision_control/`(ROS2 카메라·YOLO 노드, `vision.yaml`, `vision_pose_best.pt`), `yolo_dataset_tool.py`, `yolo_finetune.py`, `yolo_pose_live.py`, `requirements-training.txt`, `week9-constraints.txt` |

---

## 2. YOLO + OpenCV 2단계 파란 큐브 검출 파이프라인 (제안)

과제 규정상 **YOLO 모델 사용이 필수**이므로, 기존 OpenCV 단일 검출을 대체하는 대신 **YOLO 전처리 + OpenCV 정밀 후처리** 2단계 구조를 권장합니다.

```text
상단 CSI 프레임 (180° 회전)
   │
   ▼  [1단계: YOLO 전처리 — ROI 후보 추출]
   │  · Week 9 파인튜닝 YOLO 모델로 파란 큐브의 대략적 위치(BBox / keypoint) 검출
   │  · 책상 주변 파란 소품·손·작업판 바깥 배경 오검출을 1차 차단
   │
   ▼  [2단계: OpenCV 정밀 검출 — 중심·회전각 추출]
   │  · YOLO가 잡은 ROI(+소폭 패딩) 내부에서만 OpenCV 색 분할 수행
   │  · 고정 HSV 단독은 측면 조명(side_light_shadow r3/r4)에서 미검출이 발생하므로,
   │    상대 색도(LAB b* 채널 + B-max(R,G)) 기반 마스크로 큐브 외곽 추출
   │  · 1080p ROI 컨투어/minAreaRect로 서브픽셀 중심 (u, v) 및 yaw (mod 90°) 정밀 계산
   │
   ▼  [좌표 변환 & 가림 처리]
      · 호모그래피(board_h / touch_h)로 보드·로봇 좌표 변환
      · 접근·운반 중 손목 카메라 가림 시에는 기존 면적 필터 및 FK 추적으로 연계
```

- **기대 효과**:
  1. 과제 필수 YOLO 사용 요건을 명확히 충족하면서, YOLO 바운딩박스 자체의 중심 떨림·각도 부재 문제를 OpenCV 정밀 후처리로 보완합니다.
  2. 전체 화면이 아닌 YOLO ROI 내부만 OpenCV로 처리하므로 조명 변화나 외부 배경에 의한 오검출(FP)을 크게 줄일 수 있습니다.

---

## 3. Lab 410 실물 환경 핵심 실측 요약

> **하드웨어 안전 필수 확인**: 실물 `wrist_roll`은 손목 카메라 케이블 때문에 **`[+0.0414, +2.9069] rad` (수평 `+1.542 rad`) 구간만 안전**합니다. 음수(`-1.52 rad` 등)를 명령하면 180° 회전하며 케이블이 감기므로 절대 금지합니다.

| 항목 | 실측 결과 | 실물 적용 시 참고사항 |
|---|---|---|
| 상단 CSI 카메라 방향 | **`180°` 회전 필수** (`flip=2` 또는 `cv2.ROTATE_180`) | 작업판 5점 호모그래피 최대 잔차 `0.24 mm`, 시작–종료 드리프트 `0.15 px` |
| 6축 안전 한계 (`safe_joint_limits.json`) | `pan [-1.58, +1.79]`, `lift [-1.79, +1.61]`, `elbow [-1.64, +1.56]`, `wflex [-1.65, +1.61]`, **`wroll [+0.04, +2.91]`**, **`grip [-0.02, +2.24]`** rad | `joints.yaml` (`sign=+1`, `zero_offset=0`) 기준 |
| 베이스 XY 및 Z 영점 오프셋 (`touch_h.json`) | 로봇 FK 기준 빨간 점 `(281.4, -18.1) mm`, 목표 중심 `(396.3, -27.6) mm` (보드 대비 약 `-4°` 회전) | 실물 관절 영점 차이로 보정 전 FK Z가 실제 바닥보다 `12~21 mm` 높게 계산됨 → `touch_h.json` 기반 관절 영점(`zero_offset_rad`) 및 핸드아이 보정 필수 |
| 그리퍼 파지각 차이 (`reference_poses.json`) | 실물 25 mm 큐브 꽉 파지 **`+0.299 rad`** (`gripper_cube_firm_grasp`) | 공식 MuJoCo `robot.xml` 파지각(`-0.015 rad`)과 약 `0.31 rad (≈18°)` 오프셋 존재 → 영점 보정 또는 시뮬↔실물 매핑 필요 |
| 6축 서보 응답·지연/유격 (`servo_response_summary.json`, 시계열) | 동작 시작 지연 중앙 `0.197초(0.115~0.272초)`, `elbow_flex` 정적 잔여 오차 최대 `0.055 rad (~2.9°)`, `shoulder_lift` `0.032 rad (~1.8°)` | 학습 DR 지연(`0.08~0.28초`)·유격·처짐 범위 결정 근거 |
| 측면 조명/그림자 (`side_light_shadow/`) | 고정 HSV 기준 `r3`, `r4` 2컷 미검출 (`0/15`) | YOLO ROI + 상대 색도(`LAB b*`) 기반 검출기 보완 권장 |
