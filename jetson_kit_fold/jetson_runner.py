#!/usr/bin/env python3
"""Step 5 & 6: Standalone Lab 410 Jetson V4 48D Pure-NumPy RL Policy Runner.

Features:
  - Pure-NumPy 48D Actor inference (~0.5 ms/step, zero PyTorch/MuJoCo/SB3 dependency!)
  - Exact official robot.xml 6-joint jaw_pads FK (0.00 um) & 5-DOF IK
  - 3-layer hardware joint safety clamp (solve_ik + final np.clip before publish + arm_io_node.py)
  - Supports CSI GStreamer (--camera csi), USB (--camera 0), or ROS 2 topic (--camera /top_cam)
  - Supports OpenCV (--detector opencv), YOLO (--detector yolo), and Hybrid (--detector hybrid)
  - Automatic calibrated goal_center_robot_xy loading from homography.json
  - Torque-OFF safety --dry-run mode (full camera + RL inference without publishing /joint_targets)
  - Automatic annotated video (logs/trial_*.mp4) & CSV telemetry (logs/trial_*.csv) recording!
"""
from __future__ import annotations

import argparse
import ast
import csv
import re
from datetime import datetime
import json
import signal
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

from camera_io import TopCameraSource, load_hsv_config
from kinematics import CHAIN_OFFSETS, ArmKinematics
from vision import CubeDetection, HomographyMapper, OpenCVCubeDetector, YoloHybridCubeDetector

KIT = Path(__file__).resolve().parent
GRIP_LOW_RAD = 0.04
GRIP_HIGH_RAD = 0.68
# Lab 410 wrist camera cable: the real wrist_roll must stay in this range (negative roll winds the cable).
REAL_SAFE_ROLL_RAD = (0.05, 2.90)
# Checkerboard coordinates of the 5 calibrate_arm_camera.py touch points (same order as its POINT_LABELS)
KIT_BOARD_POINTS_M = [(0.270, 0.0), (0.270, 0.060), (0.270, -0.060), (0.300, 0.0), (0.390, 0.0)]
# shoulder_pan rotates about this base_link XY point; FK(pan + d) == rotate(FK, -d) about it
PAN_AXIS_XY = np.array(CHAIN_OFFSETS[0, :2], dtype=np.float64)
MAX_BOARD_ALIGN_RAD = np.deg2rad(10.0)


def _rot2(a: float) -> np.ndarray:
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], dtype=np.float64)


def estimate_board_alignment(h_raw: dict) -> tuple[float, np.ndarray, int]:
    """Board yaw relative to the real robot from hand-eye touch points.

    Returns (alpha, residual_xy_m, n_points). Rotating the robot frame by alpha about the shoulder_pan axis
    (equivalently shoulder_pan_virtual = shoulder_pan_real - alpha) puts the checkerboard back at its simulation
    pose; residual_xy_m is the translation that remains (the policy is trained for ~+-12 mm of it).
    """
    board, robot = [], []
    pts = h_raw.get("calibration_points_robot_xy")
    if pts is not None and len(pts) == len(KIT_BOARD_POINTS_M):
        board, robot = list(KIT_BOARD_POINTS_M), [list(map(float, p[:2])) for p in pts]
    elif "samples" in h_raw:  # Lab 410 shared touch_h.json format: labels carry "(x_mm, y_mm)"
        smp = h_raw["samples"]
        if isinstance(smp, str):
            smp = ast.literal_eval(smp)
        for sm in smp:
            # labels end with "..., x_mm, y_mm)" e.g. "(270, +60)" or "(빨간 점에서 위로 2칸, 390, 0)"
            m = re.search(r"([-+]?\d+(?:\.\d+)?),\s*([-+]?\d+(?:\.\d+)?)\)\s*$", str(sm.get("label", "")))
            if m and "fk_xyz_m" in sm:
                board.append((float(m.group(1)) / 1000.0, float(m.group(2)) / 1000.0))
                robot.append([float(v) for v in sm["fk_xyz_m"][:2]])
    if len(board) < 3:
        return 0.0, np.zeros(2), len(board)
    B, P = np.asarray(board, dtype=np.float64), np.asarray(robot, dtype=np.float64)
    Hm = (B - B.mean(0)).T @ (P - P.mean(0))
    theta = float(np.arctan2(Hm[0, 1] - Hm[1, 0], Hm[0, 0] + Hm[1, 1]))   # board -> robot yaw
    alpha = -theta
    V = PAN_AXIS_XY + (P - PAN_AXIS_XY) @ _rot2(alpha).T
    return alpha, (V - B).mean(0), len(B)


# ---- 접힌 시작 자세 (Lab 410 규정: 팔을 접은 상태에서 시작) ----
# 접힌 자세에서는 위 카메라가 작업판을 가리지 않으므로 큐브 위치를 먼저 확정하고, 안전 경로로 준비 자세까지 편 뒤 정책을 시작한다.
UNFOLD_VEL_RAD_S = np.array([0.30, 0.30, 0.30, 0.40, 0.45, 0.50], dtype=np.float64)  # arm_io_node 한계(0.35/0.35/0.35/0.45/0.55/0.60)보다 낮게
UNFOLD_RAMP_S = 0.5
CUBE_ZONE_X_M = 0.235       # 큐브가 놓이는 구역 시작 (x 0.27 m - 큐브 반폭 - 여유)
UNFOLD_SAFE_Z_M = 0.050     # 큐브 구역 위를 지날 때 집게 핀치점·패드의 최저 높이 (큐브 윗면 0.020 m)
UNFOLD_ABORT_Z_M = 0.032
FOLDED_LIFT_RAD = -1.0      # shoulder_lift가 이보다 작으면 접힌 자세로 본다
# 접힌 자세 시작 모델(manifest start_mode=folded)이 학습한 시작 자세 범위 (시뮬 각도: pan, lift, elbow, wrist_flex, roll, gripper)
FOLD_TRAIN_LOW = np.array([-0.03, -1.74, 1.38, 0.95, 1.55, 0.02])
FOLD_TRAIN_HIGH = np.array([0.03, -1.60, 1.58, 1.35, 1.70, 0.30])
OBSERVE_FRAMES = 8
OBSERVE_SPREAD_M = 0.004
OBSERVE_TIMEOUT_S = 12.0
AREA_GATE_RATIO = 0.85      # 큐브를 쥐지 않은 동안 면적이 기준의 85% 미만이면 (팔에 일부 가림) 위치를 갱신하지 않는다 (--area-gate)
# 12-19 실물 fold7 로그 10회: 0.6이면 팔이 큐브 위로 올 때 가까운 쪽이 먼저 가려져 보이는 부분의 중심이 x +2~4.5 mm(한 번은 18 mm)
# 밀린 채 고정됐다. 0.85면 1.4 mm 안. 먼 오른쪽 구석의 45도 큐브 두 번은 이렇게 밀린 위치로 닫아 빈 집게가 됐다.
# 큐브는 쥐기 전에 움직이지 않으므로 갱신을 덜 해도 마지막 위치가 맞다. 이전과 같게 하려면 --area-gate 0.6
# 쥔 큐브 운반 높이 (12-19 실물 fold7 8회 성공 로그): 쥔 뒤 0.4~0.8초 동안 큐브가 바닥 8 mm 안에 있는 채로 집게가 3~27 mm
# 움직였고(5회는 15 mm 넘게 끌림), 4회는 옮기는 도중 집게 높이가 쥘 때 높이(약 10 mm)까지 내려갔다. 목표 근처에서도 큐브를 내려놓은 채
# 3~7 mm(한 번 20 mm) 밀었다. 시뮬은 들기 전 20 mm 끌기를 허용해서 정책이 낮게 옮기는 법을 배웠다. 그래서 쥔 동안에는
# (1) 큐브가 CARRY_LIFT_M만큼 뜰 때까지 수평 명령을 쥔 자리에 묶고 (최대 CARRY_LIFT_MAX_S), (2) 쥔 큐브 위치가 목표 중심에서
# CARRY_RELEASE_R_M보다 멀면 집게 명령 높이를 CARRY_Z_MIN_M 이상으로 둔다 (성공 로그의 운반 중앙 높이 45 mm보다 낮음). 0이면 끔.
CARRY_Z_MIN_M = 0.035
# 옆으로 쓸기 방지 (12-19 실물 오른쪽 큐브 7회 모두): 정책이 큐브보다 왼쪽으로 약 25 mm 벗어난 채(열린 오른쪽 턱이 큐브 바로 위)
# 집게 높이 34~43 mm까지 먼저 내려간 뒤 초당 60~110 mm로 오른쪽으로 옮겨 턱으로 큐브를 쳤다 (가운데·왼쪽은 70 mm 높이에서 맞춘 뒤 내려옴,
# 시뮬에서도 오른쪽에서만 크게 휨). 집게가 열려 있고 큐브 근처에서 턱 중점이 큐브와 닫는 방향으로 SWEEP_ON_M보다 벗어나 있으면
# 집게 명령 높이를 SWEEP_Z_M 이상으로 두고, 그보다 낮으면 먼저 올라갈 때까지 수평 명령을 묶는다. SWEEP_OFF_M 안으로 맞추면 풀려서
# 정책대로 내려간다. 한 번에 SWEEP_MAX_S보다 오래 걸리면 그 접근에서는 풀어 준다 (맴돌기 방지). --sweep-z-mm 0이면 끔.
# 12-19 실물 시험용으로 기본 켬. 예전 저장소 하네스(유격·처짐 없음)는 실물의 낮은 높이 쓸기를 재현하지 못했고, 켜면 오른쪽 12자리 6 -> 5,
# 시드 0~9 9 -> 9였다 (한 자리는 50 mm에 묶인 동안 정책이 더 오른쪽으로 가서 빗나감). 실물에서 나쁘면 --sweep-z-mm 0으로 끈다.
SWEEP_Z_M = 0.050
SWEEP_ON_M = 0.010
SWEEP_OFF_M = 0.007
SWEEP_NEAR_M = 0.045
SWEEP_GOAL_R_M = 0.050
SWEEP_LIFT_SLACK_M = 0.008
SWEEP_JAW_OPEN_RAD = 0.45
SWEEP_MAX_S = 2.5
CARRY_RELEASE_R_M = 0.015
CARRY_LIFT_M = 0.008
CARRY_LIFT_MAX_S = 0.8
SLIP_RESTORE_S = 1.5        # 쥔 것으로 본 뒤 이 시간 안에 턱이 끝까지 닫히면(빈 집게) 큐브 위치를 쥐기 전 카메라 위치로 되돌린다 (0이면 끔)
SLIP_RESTORE_NEAR_M = 0.040 # 그 사이 집게가 쥐기 전 위치에서 이 거리 안에 있을 때만 (옮기다 떨어뜨린 경우는 제외)
# 12-19 실물 000925: 빈 집게가 될 때마다 큐브 위치가 집게 FK를 따라 목표 쪽으로 5~10 mm씩 끌려가(-40 -> -7 mm) 다시 집지 못했다.
JAW_HOLD_RAD = 0.35         # 시뮬 기준 그리퍼 각이 이보다 작으면 큐브를 쥔 상태로 본다
SETTLE_TOL_RAD = 0.06
RELEASE_MIN_JAW_RAD = 0.45  # task.yaml release_min_jaw_rad (시뮬 성공 판정과 같은 값)
# 집었다가 목표 안에서 놓은 상태(턱 0.45 rad 이상)가 이 시간 유지되면 정책을 멈추고 집게를 위로 빼낸다. 규정의 2초 유지는
# 큐브 상태 조건이라, 정책을 멈춘 뒤 팔이 빠지는 동안에도 큐브가 그대로 있으면 채워진다. 2초로 늘리지 않는 이유: 놓은 뒤
# 집게가 큐브 위에 머무는 동안 위 카메라가 큐브를 가려 위치를 갱신할 수 없고 (실물 075512도 면적 30% 미만), 시뮬 하네스에서
# 정책이 큐브를 다시 집으러 감 (2초: 10회 중 2~3회 성공, 1초: 5~6회. 순수 시뮬은 가림이 없어 다시 집지 않음)
SUCCESS_HOLD_S = 1.0
# 조교 답변(12-10 Q5): 성공은 큐브 밑면 전체가 목표 안에 2초 이상 있어야 한다. 실행기는 큐브의 회전(yaw)을 모르므로, 정지 판정에
# 쓰는 목표 상자를 이만큼 줄일 수 있다 (12.5 mm = 큐브 반폭, 큐브가 목표 축과 나란할 때 밑면 전체가 들어가는 중심 범위). 줄이면
# 중심만 들어가고 밑면이 걸친 경우에 멈추지 않고 정책을 이어 간다. 기본값 0인 이유 (zpp7 150k, 12-10): 시뮬 참값 위치로는 12.5 mm가
# 240회 중 215 -> 223으로 좋았지만, 놓을 때 큐브 위치를 집게 FK로 추정하는 하네스에서는 추정이 x로 약 2 mm 어긋나 이미 성공한
# 큐브를 다시 건드리는 경우가 생겨 37 -> 36/40, 10 mm는 시뮬·하네스 모두 0과 같았다. 정책이 이어 가도 다시 놓은 자리가 여전히
# 걸치는 경우가 많았다.
SUCCESS_SHRINK_M = 0.0
# 12-12 (v16): 멈춤 판정 변형. 큐브 중심이 목표 중앙 16 mm(= 반폭 25 - 9) 밖이면 큐브가 목표 축과 나란해도 밑면이 걸치므로,
# 바로 멈추지 않고 정책이 다시 쥐어 고칠 기회를 준다. 정책이 놓고 위로 물러나면(EE z > 60 mm) 또는 턱이 3초 열려 있으면 멈춘다.
# 시뮬 격자(v15 가중치) 1046 -> 1056/1120 (밑면 넘침 52 -> 31). --stop-mode 1이면 이전과 같다.
STOP_MODE_DEFAULT = 2
STOP_FAST_M = 0.009
STOP_RET_Z_M = 0.060
STOP_LONG_S = 3.0
# 12-12 저녁: 실물 정책 루프는 약 16 Hz(60 ms)인데 관절 속도 제한을 고정 dt(50 ms)로 계산하면 관절이 설계 속도(control.yaml)의 83%로만 움직인다.
# real이면 실제 루프 주기(50~75 ms로 자름)로 계산해 시뮬과 같은 rad/s로 움직인다. hybrid는 큐브 추정이 목표 중심에서 LOOP_DT_NEAR_GOAL_M 밖일 때만
# real이고 목표 근처(놓기)는 이전과 같아 한 걸음당 움직임이 학습 때와 같다. fixed면 이전 실행기와 같다 (--loop-dt).
LOOP_DT_MODE_DEFAULT = "hybrid"
LOOP_DT_MAX_S = 0.075
LOOP_DT_NEAR_GOAL_M = 0.050

# ---- 쥔 큐브 위치 추적 (12-08 실물 시험: 옮기는 동안 손목이 큐브를 가려 위치가 멈추거나 일부만 보여 10~25 mm 밀리면,
# 정책이 '놓쳤다'고 보고 집게를 풀거나 공중에서 열었다) ----
# 큐브를 쥐었다고 판단되는 동안에는 카메라 대신 FK로 계산한 집게 사이 위치를 큐브 위치로 쓴다 (시뮬 관측과 같은 기준).
HOLD_JAW_MIN_RAD = 0.075    # 이보다 닫히면 턱 사이에 큐브가 없다 (실물 빈 집게 0.05~0.06, 큐브를 쥐면 약 0.12)
HOLD_JAW_MAX_RAD = 0.30
HOLD_ENTER_S = 0.25         # 닫는 명령인데 턱이 큐브에 막혀 멈춘 상태가 이 시간 이어지면 쥔 것으로 본다
HOLD_NEAR_M = 0.030         # 쥘 때 집게 위치가 마지막 큐브 위치에서 이 거리 안이어야 한다
HOLD_MAX_Z_M = 0.045
HOLD_CUBE_LOCAL_M = np.array([0.0002, 0.0067, 0.0037], dtype=np.float64)  # 시뮬에서 쥔 큐브 중심 - 턱 사이 중점 (집게 좌표, 평균)
SIM_CAM_ORIGIN_M = np.array([0.29084, 0.03815, 0.50913], dtype=np.float64)  # 시뮬 위 카메라 (관측 시차 계산용)
SIM_CUBE_TOP_Z_M = 0.02015
SIM_CUBE_HALF_M = 0.0125
GOAL_DRAW_BGR = (255, 0, 255)
# 쥔 동안 집게를 조이는 정도 제한 (12-08 실물: 비스듬한 큐브를 모서리로 물면 턱이 0.22 rad에서 멈춰 명령과 0.18 rad 차이로
# 계속 조였고, 그동안 팔 전체가 7초 멈춤 = 집게 서보 과부하로 arm_io_node 쓰기 실패 추정). 정상으로 쥘 때 차이는 0.075~0.08 rad.
# v8 모델은 학습 환경에도 같은 범위를 넣어 학습했다 (emb_tp_v4_realft GRIP_SQ_CAP_RAD=0.09: 양쪽 턱이 큐브에 닿아 있으면
# 실제로 보내는 집게 명령만 제한하고 정책 내부 명령·관측은 그대로 = 이 실행기와 같은 방식). 넘으면 감점(REALFT_GRIPPEN_W=0.1)도 함께 줌
GRIP_SQUEEZE_MAX_RAD = 0.09
# 놓을 때 턱이 열리는 동안 정책은 집게를 이미 옮기기 시작하므로, 턱이 쥔 각도(쥔 동안 최솟값)보다 이만큼 넘게 열리면
# 큐브가 풀린 것으로 보고 그 직전 FK 위치에 큐브 관측을 고정한다 (12-08 실물: 운반 중 턱은 최솟값보다 최대 0.032 rad 올라감.
# 시뮬: 턱 0.35까지 따라가면 놓은 위치와 11 mm 어긋나, 놓은 뒤 정책이 큐브를 다시 집으러 감)
HOLD_FIRM_RAD = 0.05
# 정책 EE 명령 높이 상한 (12-09 시뮬: 큐브가 로봇 오른쪽(-y) 가장자리에 있으면 정책이 큐브 위로 145 mm까지 올라가
# 손목 기울기 최소 자세에서 멈추는 일이 있었다. 상한 90 mm로 잡음 있는 조건의 '준비 자세 멈춤'이 7/60 -> 1/60,
# -y 가장자리 현실 조건 성공 28/60 -> 39/60. 정상 집기·운반은 이 높이 아래라 성공률 변화 없음. 관측 정규화는 그대로)
# v8 모델은 학습 환경에도 같은 행동 범위를 넣어 학습했다 (emb_tp_v4_realft EE_CMD_Z_MAX_M=0.09, 집게 높이가 90 mm를 넘으면
# 1 cm당 0.02 감점도 함께 줌). 정책 입장에서는 작업 공간 한계(ee_ws)와 같은 행동 범위이고, 실행기만의 보정이 아님
EE_CMD_Z_MAX_M = 0.090
# 정책에 보여 줄 목표를 옮기는 조준 보정 (정책 좌표 mm). 시뮬 이득이 작아 기본은 끔 (--aim-offset-mm로 시험)
AIM_OFFSET_MM = (0.0, 0.0)
# 오른쪽(-y) 가장자리 큐브 보정 (12-09 시뮬): 큐브가 정책 좌표 y < -45 mm에 있으면 정책이 큐브 위에서 머뭇거리는 일이 잦다
# (y -60~-45 mm 성공 24/40, -45~-35 mm 39/40). 큐브를 확인한 뒤 장면(작업판 = 큐브 + 목표)을 어깨 회전축 중심으로
# 필요한 만큼만 더 돌려 정책에는 큐브가 y = EDGE_ROT_TARGET_Y_M에 있는 것처럼 보여 준다 (가상 shoulder_pan 보정과 같은 방식).
# 시뮬 y -60~-45 mm: 잡음 있는 조건 24/40 -> 32/40, 현실 조건 27/40 -> 32/40. y >= -40 mm인 큐브는 변화 없음.
# v8 모델은 학습 환경에서도 같은 방식으로 장면을 돌려 학습했다 (emb_tp_v4_realft VIRT_TARGET_Y=-0.040, VIRT_MAX=0.045,
# 학습 큐브의 25%를 y -60~-45 mm에 배치). 작업판 회전 보정([CALIB])처럼 학습과 실물에 공통인 관측 좌표 변환
EDGE_ROT_TARGET_Y_M = -0.040
EDGE_ROT_MAX_RAD = 0.045
# 12-11: 먼 쪽(정책 좌표 x >= 315 mm) 오른쪽 가장자리 큐브만 회전 상한을 키운다. 먼 오른쪽 끝(작업판 (330, -55~-60) mm)에서
# 2.58°로는 정책이 큐브 위 90 mm 높이 상한·pitch 하한에 걸려 멈추는 일이 많다 (접힌 자세 시작 시뮬 고정 자리 72회: 2.58° 36, 먼 쪽 4.0° 42;
# 하네스 먼 오른쪽 12자리 x 5번: fold2 40/60, fold3 46/60). 먼 구석 80·가장자리 80 결과는 2.58°와 같거나 1회 많다. 0이면 fold2와 같다.
EDGE_ROT_FAR_X_M = 0.315
EDGE_ROT_FAR_MAX_RAD = 0.0700
# 멈춤 탐색 (12-11 시뮬·하네스·실물 ddd4 분석): 큐브가 먼 오른쪽 구석(x 320~335, y -60~-45 mm)에 있으면 결정적 정책(평균 행동)이
# 큐브 위에서 '더 위로 + 집게를 더 눕혀' 행동을 내는데, 둘 다 범위(높이 상한 90 mm·pitch 하한 0.52)에 막혀 같은 자세에 고정된다
# (잡음 없는 시뮬도 같은 자리에서 30초 동안 멈춤, 실물 ddd4 trial_025623은 큐브 위 45 mm에서 10초 멈춤). 관측 잡음·높이 상한을 바꿔도
# 빠져나오지 못한다. SAC 정책은 평균과 표준편차를 함께 내는 확률 정책이고 학습도 이 분포에서 행동을 뽑아 했으므로, 집게가 열린 채
# (쥐지 않음) EE가 STALL_WINDOW_S 동안 STALL_MOVE_M 안에 머물면 다음 STALL_EXPLORE_S 동안만 정책 분포에서 행동을 뽑는다
# (집게를 닫기 시작하면 바로 평균 행동으로 돌아감). 항상 분포에서 뽑으면 시뮬 현실 조건 320회 291 -> 279로 정밀도가 떨어지고,
# 멈췄을 때만 뽑으면 291 -> 291 그대로다.
STALL_WINDOW_S = 1.0
STALL_MOVE_M = 0.003
STALL_JAW_OPEN_RAD = 0.40   # 이보다 열려 있어야 멈춤으로 본다 (쥐는 중·쥔 상태는 제외)
STALL_GRASP_RAD = 0.35      # 탐색 중 턱이 이보다 닫히면 탐색을 끝낸다
STALL_EXPLORE_S = 3.0       # 0이면 끔 (--stall-explore-s)
# 관절 상태 구독 대기열 깊이 (12-11 실물 ddd4 분석): arm_io_node는 관절 상태를 20 Hz로 보내는데, 실행기 정책 루프는 카메라·탐지·기록
# 때문에 약 16 Hz로 돌고 루프마다 spin_once로 메시지를 하나만 꺼낸다. 깊이가 10이면 대기열이 늘 가득 차서 정책이 약 0.5초 전 관절값을 본다
# (실물 v11 기록: 명령보다 측정값이 0.65~0.76초 늦음. 하네스에 같은 대기열을 넣으면 0.67초로 같아지고, 처음 집기 4~9초·성공 정지 17~20초로
# 실물처럼 느려짐). 깊이 1이면 가장 최근 메시지만 남아 지연이 약 0.1초로 줄어든다. --js-queue-depth 10이면 v11과 같다
JS_QUEUE_DEPTH = 1
# 중력 처짐 보정 (12-11 실물 ddd4 분석, 조교 답변: ROS2 기반에서 중력 처짐 등 입력·출력 오차를 일괄 보정하는 것은 허용):
# 실물 서보는 같은 명령에서 시뮬보다 shoulder_lift 약 +0.03, elbow 약 +0.02, wrist_flex 약 +0.006 rad 처진다 (시뮬 서보는 0.0005 rad).
# 처짐 = SAG_K * 중력 토크 + SAG_C (ddd4 21회 회귀, 토크는 관측 범위 안으로 자름, 결과는 0~SAG_MAX_RAD).
# 중력 토크는 시뮬 모델에서 맞춘 근사식 (R2 0.999): GRAV_W @ [cos a, sin a, cos(a+b), sin(a+b), cos(a+b+c), sin(a+b+c), 1], a=lift b=elbow c=wrist_flex
SAG_COMP = False
GRAV_W = np.array([[-0.08599, -0.40211, -0.33556, -0.01226, -0.11665, -0.00059, 0.00009],
                   [-0.00006, 0.00009, -0.33556, -0.01226, -0.11665, -0.00059, 0.00009],
                   [-0.00006, 0.00009, 0.00006, 0.00013, -0.11665, -0.00059, 0.00009]])
SAG_K = np.array([-0.049, -0.20, -0.12])
SAG_C = np.array([0.002, -0.051, -0.004])
SAG_TAU_LO = np.array([-0.69, -0.43, -0.10])
SAG_TAU_HI = np.array([0.03, -0.29, -0.05])
SAG_MAX_RAD = 0.06


def predicted_sag(q: np.ndarray) -> np.ndarray:
    """shoulder_lift, elbow_flex, wrist_flex의 예상 정지 처짐 (rad, 시뮬 관절 기준)."""
    a, b, c = float(q[1]), float(q[2]), float(q[3])
    f = np.array([np.cos(a), np.sin(a), np.cos(a + b), np.sin(a + b), np.cos(a + b + c), np.sin(a + b + c), 1.0])
    tau = np.clip(GRAV_W @ f, SAG_TAU_LO, SAG_TAU_HI)
    return np.clip(SAG_K * tau + SAG_C, 0.0, SAG_MAX_RAD)
# 처음 큐브 탐지는 YOLO로 한다 (과제 공지: 처음 객체 탐지를 OpenCV만으로 하면 안 되고, YOLO 탐지 + OpenCV 전처리·후처리는 가능).
# 접힌 자세에서 YOLO가 시작 구역 안의 큐브 박스를 찾으면, 같은 프레임의 그 박스 안에서만 HSV로 큐브 윗면 중심을 보정한다 (후처리).
# 연속 OBSERVE_FRAMES장이 같은 자리면 확정한다. 정책 중에는 이렇게 확정한 큐브를 HSV로 추적한다 (확정 위치에서 80 mm 안의 검출만 사용).
YOLO_CHECK_CONF = 0.25      # YOLO predict 신뢰도 하한 (화면 표시용)
YOLO_LATCH_CONF = 0.5       # 처음 탐지로 인정하는 신뢰도
YOLO_MATCH_M = 0.020        # 박스 안 HSV 중심이 YOLO 박스 중심에서 이만큼 안이어야 같은 큐브로 본다
YOLO_BOX_PAD = 0.25         # HSV 보정 영역 = YOLO 박스를 각 변 길이의 25%만큼 넓힌 영역
# --yolo-track: 정책 동안에도 YOLO가 찾은 큐브 박스 안에서만 HSV로 위치를 갱신한다. YOLO는 별도 스레드에서 최신 프레임을 계속 처리하고
# (20 Hz 제어 루프를 막지 않음), 제어 루프는 YOLO_TRACK_MAX_AGE_S보다 오래된 박스는 쓰지 않는다 (그동안은 위치를 갱신하지 않음).
YOLO_TRACK_MAX_AGE_S = 0.5
YOLO_TRACK_NEAR_M = 0.08    # 마지막 큐브 위치에서 이 거리 안의 YOLO 박스만 같은 큐브로 본다 (HSV 갱신 거리 제한과 같음)
# YOLO로 확정한 경우 HSV 면적 기준이 없다: 정책 첫 YOLO_REF_S초(준비 자세, 팔이 큐브를 가리지 않음) 동안 확정 위치 근처 HSV 검출 면적의
# 최댓값을 기준으로 삼아 HSV 갱신을 다시 쓴다 (시뮬: HSV 갱신 없이 확정 위치만 쓰면 10개 중 5개, 갱신하면 9개 성공)
YOLO_REF_S = 1.0
START_ZONE_XY = ((0.245, 0.355), (-0.085, 0.085))  # 규정 시작 범위 X [0.270, 0.330], Y [-0.060, 0.060] + 25 mm


def edge_rotation_rad(cube_xy_v: np.ndarray, target_y: float, max_rad: float) -> float:
    """정책 좌표 큐브 XY를 어깨 회전축(PAN_AXIS_XY) 중심으로 돌려 y >= target_y가 되게 하는 회전량 (0..max_rad)."""
    if max_rad <= 0.0:
        return 0.0
    d = np.asarray(cube_xy_v, dtype=np.float64)[:2] - PAN_AXIS_XY
    r = float(np.hypot(d[0], d[1]))
    if r < 1e-6 or float(cube_xy_v[1]) >= target_y:
        return 0.0
    a_c = float(np.arctan2(d[1], d[0]))
    a_t = float(np.arcsin(np.clip((target_y - PAN_AXIS_XY[1]) / r, -1.0, 1.0)))
    return float(min(max(0.0, a_t - a_c), max_rad))


def held_cube_obs_xy(kin: ArmKinematics, q6: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """쥔 큐브의 중심 (정책 좌표)과, 시뮬 관측과 같은 위 카메라 시차를 넣은 관측 xy."""
    _, _, gap_mid, _ = kin.jaw_pads(q6)
    _, _, _, R_g = kin.fk(q6[:5])
    c = gap_mid + R_g @ HOLD_CUBE_LOCAL_M
    top = float(c[2]) + SIM_CUBE_HALF_M
    xy = c[:2].copy()
    if top - SIM_CUBE_TOP_Z_M > 1e-5 and SIM_CAM_ORIGIN_M[2] > c[2] + 0.05:
        t_ratio = (SIM_CAM_ORIGIN_M[2] - SIM_CUBE_TOP_Z_M) / (SIM_CAM_ORIGIN_M[2] - top)
        xy = SIM_CAM_ORIGIN_M[:2] + (c[:2] - SIM_CAM_ORIGIN_M[:2]) * t_ratio
    return c, xy


def _trap_s(t: float, T: float, Tr: float) -> float:
    """Trapezoidal time scaling 0 -> 1 over T seconds with Tr-second ramps (peak rate 1/(T-Tr))."""
    if t <= 0.0:
        return 0.0
    if t >= T:
        return 1.0
    vmax = 1.0 / (T - Tr)
    a = vmax / Tr
    if t < Tr:
        return 0.5 * a * t * t
    if t < T - Tr:
        return 0.5 * a * Tr * Tr + vmax * (t - Tr)
    tt = T - t
    return 1.0 - 0.5 * a * tt * tt


def plan_joint_path(q_from: np.ndarray, q_to: np.ndarray, hz: float,
                    vel: np.ndarray = UNFOLD_VEL_RAD_S, ramp_s: float = UNFOLD_RAMP_S) -> list[np.ndarray]:
    """Synchronized joint-space path (all joints arrive together, each joint peak speed <= vel)."""
    q_from = np.asarray(q_from, dtype=np.float64)
    q_to = np.asarray(q_to, dtype=np.float64)
    t_cruise = max(float(np.max(np.abs(q_to - q_from) / vel)), 1.0 / hz)
    Tr = min(ramp_s, t_cruise)
    T = t_cruise + Tr
    n = int(np.ceil(T * hz))
    return [q_from + _trap_s(k / hz, T, Tr) * (q_to - q_from) for k in range(1, n + 1)]


def zone_min_z(path: list[np.ndarray], kin: ArmKinematics) -> float:
    """Lowest pinch/pad height while the jaws are above the cube zone (x > CUBE_ZONE_X_M)."""
    zmin = float("inf")
    for q in path:
        pinch = kin.fk(q[:5])[0]
        p_fixed, p_moving, _, _ = kin.jaw_pads(q)
        for p in (pinch, p_fixed, p_moving):
            if p[0] > CUBE_ZONE_X_M:
                zmin = min(zmin, float(p[2]))
    return zmin


def plan_unfold(q_from: np.ndarray, q_to: np.ndarray, kin: ArmKinematics, hz: float) -> tuple[list[np.ndarray], str, float]:
    """Folded start -> ready. Straight synchronized path if it clears the cube zone, else wrist first."""
    path = plan_joint_path(q_from, q_to, hz)
    z = zone_min_z(path, kin)
    if z >= UNFOLD_SAFE_Z_M:
        return path, "straight", z
    mid = np.asarray(q_from, dtype=np.float64).copy()
    mid[3] = q_to[3]
    mid[5] = q_to[5]
    path2 = plan_joint_path(q_from, mid, hz) + plan_joint_path(mid, q_to, hz)
    return path2, "wrist_first", zone_min_z(path2, kin)


def load_hw_limits(kit_dir: Path, joint_names: list[str]) -> tuple[np.ndarray, np.ndarray] | None:
    """arm_io_node joint limits (real encoder frame) with a 0.01 rad margin; None if joints.yaml is missing."""
    p = Path(kit_dir) / "config/joints.yaml"
    if not p.exists():
        return None
    lim = yaml.safe_load(p.read_text(encoding="utf-8"))["limit_rad"]
    lo = np.array([float(lim[n][0]) for n in joint_names], dtype=np.float64) + 0.01
    hi = np.array([float(lim[n][1]) for n in joint_names], dtype=np.float64) - 0.01
    return lo, hi


class NumpyPolicy:
    def __init__(self, path: Path):
        d = np.load(path, allow_pickle=False)
        n = int(d["num_layers"])
        self.act = str(d["activation"])
        self.squash = bool(int(d["squash"]))
        self.layers = [(d[f"W{i}"], d[f"b{i}"]) for i in range(n)]
        # SAC 표준편차 층 (log_std, SB3와 같이 [-20, 2]로 자름). 없으면 항상 평균 행동만 쓴다
        self.log_std = (d["Wls"], d["bls"]) if "Wls" in d.files else None
        self.rng = np.random.default_rng()

    def predict(self, obs: np.ndarray, sample: bool = False) -> np.ndarray:
        x = np.asarray(obs, dtype=np.float32)
        h = x
        for i, (W, b) in enumerate(self.layers):
            if i == len(self.layers) - 1:
                h = x  # 마지막 은닉층 출력 (평균 층과 표준편차 층이 같이 씀)
            x = x @ W.T + b
            if i < len(self.layers) - 1:
                x = np.tanh(x) if self.act == "tanh" else np.maximum(0.0, x)
        if sample and self.log_std is not None:
            ls = np.clip(h @ self.log_std[0].T + self.log_std[1], -20.0, 2.0)
            x = x + np.exp(ls) * self.rng.standard_normal(x.shape).astype(np.float32)
        if self.squash:
            x = np.tanh(x)
        return np.clip(x, -1.0, 1.0)


class PolicyController:
    """Pure-NumPy V4 48D observation builder + Actor MLP + 5-DOF IK + velocity-limited safety clamp."""

    def __init__(self, kit_dir: Path = KIT):
        self.kit_dir = Path(kit_dir)
        # Support both flat (jetson_kit/) and structured (config/, models/) kit layouts
        ctrl_path = self.kit_dir / "config/control.yaml"
        if not ctrl_path.exists():
            ctrl_path = self.kit_dir / "control.yaml"
        man_path = self.kit_dir / "models/manifest.json"
        if not man_path.exists():
            man_path = self.kit_dir / "manifest.json"
        w_path = self.kit_dir / "models/actor_weights.npz"
        if not w_path.exists():
            w_path = self.kit_dir / "actor_weights.npz"

        self.ctrl = yaml.safe_load(ctrl_path.read_text(encoding="utf-8"))
        self.manifest = json.loads(man_path.read_text(encoding="utf-8"))
        self.policy = NumpyPolicy(w_path)
        self.stall_explore_s = 0.0  # run_ros2_live에서 --stall-explore-s로 정함 (자체 시험은 끔)
        self.stall_hist, self.stall_left, self.stall_count = [], 0, 0

        self.action_mode = self.manifest["action_mode"]
        self.joint_names = list(self.ctrl["joint_names"])
        self.q_low = np.array(self.ctrl["joint_low_rad"], dtype=np.float64)
        self.q_high = np.array(self.ctrl["joint_high_rad"], dtype=np.float64)
        self.max_vel = np.array(self.ctrl["max_velocity_rad_s"], dtype=np.float64)
        # Real encoder reading = simulation angle + real_minus_sim_rad (Lab 410: gripper +0.15 rad)
        self.real_minus_sim = np.array(self.ctrl.get("real_minus_sim_rad", [0.0] * 6), dtype=np.float64)
        self.base_real_minus_sim = self.real_minus_sim.copy()
        self.board_alpha = 0.0
        if not (REAL_SAFE_ROLL_RAD[0] <= self.q_low[4] + self.real_minus_sim[4] and self.q_high[4] + self.real_minus_sim[4] <= REAL_SAFE_ROLL_RAD[1]):
            raise ValueError(f"control.yaml wrist_roll limits [{self.q_low[4]}, {self.q_high[4]}] leave the cable-safe range {REAL_SAFE_ROLL_RAD}")
        self.hz = float(self.ctrl["policy_hz"])
        self.kin = ArmKinematics(self.q_low, self.q_high)
        self.goal_center = np.array(self.manifest["goal_center_m"], dtype=np.float64)
        self.goal_half_width = np.array(self.manifest.get("goal_half_width_m", [0.025, 0.025]), dtype=np.float64)
        # 정책 관측에만 쓰는 조준 보정 (성공 판정과 화면 표시는 goal_center 그대로)
        self.aim_offset = np.zeros(3, dtype=np.float64)
        self.carry_on = False
        self.cube_offset = np.zeros(2, dtype=np.float64)  # --cube-offset-mm: 쥐기 전 카메라 큐브 위치 일괄 보정 (정책 좌표)
        self.carry_z_min = CARRY_Z_MIN_M
        self.sweep_z = SWEEP_Z_M
        self.sweep_on = False
        self.sweep_steps = 0
        self.sweep_block = False
        self.sweep_count = 0
        self.carry_release_r = CARRY_RELEASE_R_M
        self.carry_xy0 = np.zeros(2, dtype=np.float64)
        self.carry_z0 = 0.0
        self.carry_lift_left = 0
        self.ee_z_cmd_max = EE_CMD_Z_MAX_M
        self.ee_ws_low = np.array(self.ctrl["ee_ws_low"], dtype=np.float64)
        self.ee_ws_high = np.array(self.ctrl["ee_ws_high"], dtype=np.float64)
        # 관측 정규화 범위: manifest obs_norm이 있으면 그 범위(학습 환경 OBS_NORM_ORIG=1과 같음), 없으면 동작 제한 범위와 같다.
        # v11 모델에서 이어 학습한 접힌 자세 모델은 관측 정규화를 원래(준비 자세 시작) 범위로 두고 동작 제한만 넓혔다.
        on = self.manifest.get("obs_norm") or {}
        self.obs_q_low = np.array(on.get("q_low", self.q_low), dtype=np.float64)
        self.obs_q_high = np.array(on.get("q_high", self.q_high), dtype=np.float64)
        self.obs_ee_low = np.array(on.get("ee_ws_low", self.ee_ws_low), dtype=np.float64)
        self.xy_center = 0.5 * (self.obs_ee_low[:2] + self.ee_ws_high[:2])
        self.xy_half = 0.5 * (self.ee_ws_high[:2] - self.obs_ee_low[:2])
        nb = self.manifest.get("ee_near_base") or {}
        self.near_base_x = float(nb.get("x_m", 0.24))
        self.near_base_slope = float(nb.get("slope", 0.0))
        self.near_base_zmax = float(nb.get("z_max_m", 0.07))
        self.ee_delta_xyz = np.array(self.ctrl["ee_delta_xyz_m"], dtype=np.float64)
        self.ee_delta_pitch = float(self.ctrl["ee_delta_pitch_rad"])
        self.ee_pitch_low = float(self.ctrl["ee_pitch_low_rad"])
        self.ee_pitch_high = float(self.ctrl["ee_pitch_high_rad"])
        self.ee_max_lead = float(self.ctrl["ee_max_lead_m"])
        self.joint_delta = np.array(self.ctrl["joint_delta_rad"], dtype=np.float64)
        self.joint_max_lead = float(self.ctrl["joint_max_lead_rad"])
        self.act_dim = 5 if self.action_mode == "ee_delta" else 6
        self.reset_state(np.array(self.ctrl["ready_rad"], dtype=np.float64))

    def set_board_alignment(self, alpha: float) -> None:
        """Virtual shoulder_pan offset: policy sees pan_real - alpha and a board rotated back by alpha."""
        self.board_alpha = float(alpha)
        self.real_minus_sim = self.base_real_minus_sim.copy()
        self.real_minus_sim[0] += self.board_alpha

    def to_virtual_xy(self, xy: np.ndarray) -> np.ndarray:
        """Robot-frame XY (hand-eye calibration) -> board-aligned virtual frame used by the policy."""
        return PAN_AXIS_XY + _rot2(self.board_alpha) @ (np.asarray(xy, dtype=np.float64)[:2] - PAN_AXIS_XY)

    def from_virtual_xy(self, xy: np.ndarray) -> np.ndarray:
        """Policy (virtual) frame XY -> robot frame XY (inverse of to_virtual_xy), used for drawing on the camera image."""
        return PAN_AXIS_XY + _rot2(-self.board_alpha) @ (np.asarray(xy, dtype=np.float64)[:2] - PAN_AXIS_XY)

    def reset_state(self, q_init: np.ndarray) -> None:
        self.q_target = np.clip(np.asarray(q_init, dtype=np.float64).copy(), self.q_low, self.q_high)
        self.q_cmd = self.q_target.copy()
        ee_xyz, ee_app, _, _ = self.kin.fk(self.q_target[:5])
        self.ee_cmd = ee_xyz.copy()
        self.pitch_cmd = float(np.clip(np.arcsin(np.clip(-ee_app[2], -1.0, 1.0)), self.ee_pitch_low, self.ee_pitch_high))
        self.prev_action = np.zeros(self.act_dim, dtype=np.float64)
        self.stall_hist = []
        self.stall_left = 0
        self.stall_count = 0

    def carry_begin(self, q: np.ndarray) -> None:
        """쥔 것으로 판단한 순간의 집게 위치를 기억한다 (들어 올리기 전 수평 이동 묶기 기준)."""
        ee, _, _, _ = self.kin.fk(q[:5])
        self.carry_xy0 = ee[:2].copy()
        self.carry_z0 = float(ee[2])
        self.carry_lift_left = int(round(CARRY_LIFT_MAX_S * self.hz))

    def _sweep_guard(self, q: np.ndarray, cube_xy: np.ndarray, ee_act: np.ndarray) -> None:
        """열린 집게가 큐브 높이에서 옆으로 쓸며 큐브를 치지 않게 한다 (SWEEP_* 설명 참고)."""
        cxy = np.asarray(cube_xy, dtype=np.float64)[:2]
        _, _, gm, _ = self.kin.jaw_pads(q)
        rel = cxy - np.asarray(gm, dtype=np.float64)[:2]
        near = float(np.linalg.norm(rel)) < SWEEP_NEAR_M and float(np.linalg.norm(cxy - self.goal_center[:2])) > SWEEP_GOAL_R_M
        if float(q[5]) < SWEEP_JAW_OPEN_RAD or not near:
            self.sweep_on, self.sweep_steps = False, 0
            if not near:
                self.sweep_block = False  # 큐브에서 멀어지거나 닫으면 다음 접근에서 다시 쓴다
            if float(q[5]) < SWEEP_JAW_OPEN_RAD:
                self.sweep_block = False
            return
        if self.sweep_block:
            return
        _, _, cls, _ = self.kin.fk(q[:5])
        c2 = np.asarray(cls, dtype=np.float64)[:2]
        c2 = c2 / (float(np.linalg.norm(c2)) + 1e-9)
        lat = abs(float(rel @ c2))
        if not self.sweep_on and lat > SWEEP_ON_M and float(ee_act[2]) < self.sweep_z + 0.02:
            self.sweep_on, self.sweep_steps = True, 0
            self.sweep_count += 1
        elif self.sweep_on and lat < SWEEP_OFF_M:
            self.sweep_on = False
        if not self.sweep_on:
            return
        self.sweep_steps += 1
        if self.sweep_steps > int(round(SWEEP_MAX_S * self.hz)):
            self.sweep_on, self.sweep_block = False, True
            return
        if float(ee_act[2]) < self.sweep_z - SWEEP_LIFT_SLACK_M:
            self.ee_cmd[:2] = ee_act[:2]  # 낮은 곳에서는 옆으로 옮기기 전에 먼저 올린다
        self.ee_cmd[2] = max(float(self.ee_cmd[2]), self.sweep_z)

    def build_obs(self, q: np.ndarray, qd: np.ndarray, cube_xy: np.ndarray) -> np.ndarray:
        q_norm = 2.0 * (q - self.obs_q_low) / (self.obs_q_high - self.obs_q_low) - 1.0
        qd_norm = np.clip(qd / np.maximum(self.max_vel, 0.1), -3.0, 3.0)
        q_err_norm = np.clip((self.q_target - q) / 0.15, -2.0, 2.0)
        ee_xyz, ee_app, ee_cls, _ = self.kin.fk(q[:5])
        ee_tgt_xyz, _, _, _ = self.kin.fk(self.q_target[:5])
        ee_norm = 2.0 * (ee_xyz - self.obs_ee_low) / (self.ee_ws_high - self.obs_ee_low) - 1.0
        ee_err_norm = np.clip((ee_tgt_xyz - ee_xyz) / 0.03, -2.0, 2.0)
        _, _, gap_mid_xyz, _ = self.kin.jaw_pads(q)
        cube_xy_norm = (cube_xy - self.xy_center) / self.xy_half
        cube_rel_ee_xy = (cube_xy - ee_xyz[:2]) / 0.15
        cube_rel_gap_xy = (cube_xy - gap_mid_xyz[:2]) / 0.15
        gc = self.goal_center + self.aim_offset
        goal_rel_ee_xyz = (gc - ee_xyz) / 0.20
        goal_rel_cube_xy = (gc[:2] - cube_xy) / 0.20
        w_g = float(np.min(self.goal_half_width))
        cube_goal_prox = np.array([np.exp(-float(np.linalg.norm(gc[:2] - cube_xy)) / w_g)], dtype=np.float64)
        raw_margin = float(np.min(self.goal_half_width - np.abs(cube_xy - gc[:2])))
        cube_goal_margin = np.array([np.clip(raw_margin / w_g, -2.0, 1.0)], dtype=np.float64)
        obs = np.concatenate([
            q_norm, qd_norm, q_err_norm, ee_norm, ee_app, ee_cls, ee_err_norm,
            cube_xy_norm, cube_rel_ee_xy, cube_rel_gap_xy, goal_rel_ee_xyz, goal_rel_cube_xy,
            cube_goal_prox, cube_goal_margin, self.prev_action,
        ]).astype(np.float32)
        return np.clip(obs, -5.0, 5.0)

    def step(self, q: np.ndarray, qd: np.ndarray, cube_xy: np.ndarray, dt: float | None = None) -> tuple[np.ndarray, np.ndarray]:
        cube_obs = np.asarray(cube_xy, dtype=np.float64)[:2]
        if not self.carry_on and np.any(self.cube_offset != 0.0):
            cube_obs = cube_obs + self.cube_offset
        obs = self.build_obs(q, qd, cube_obs)
        sample = False
        if self.stall_explore_s > 0.0 and self.policy.log_std is not None:
            ee_now, _, _, _ = self.kin.fk(q[:5])
            n_win = max(2, int(round(STALL_WINDOW_S * self.hz)))
            self.stall_hist = (self.stall_hist + [ee_now.copy()])[-n_win:]
            jaw = float(q[5])
            if self.stall_left > 0 and jaw < STALL_GRASP_RAD:
                self.stall_left = 0  # 집게를 닫기 시작함: 평균 행동으로 쥔다
            if self.stall_left <= 0 and len(self.stall_hist) == n_win and jaw > STALL_JAW_OPEN_RAD:
                spread = float(np.max(np.linalg.norm(np.asarray(self.stall_hist) - self.stall_hist[-1], axis=1)))
                if spread < STALL_MOVE_M:
                    self.stall_left = int(round(self.stall_explore_s * self.hz))
                    self.stall_count += 1
                    self.stall_hist = []
                    print(f"[EXPLORE] 정책이 {STALL_WINDOW_S:.0f}초 동안 같은 자리(EE {ee_now[0]*1000:.0f}, {ee_now[1]*1000:+.0f}, "
                          f"{ee_now[2]*1000:.0f} mm)에 멈춰 있어, {self.stall_explore_s:.0f}초 동안 SAC 정책 분포에서 행동을 뽑습니다 "
                          f"({self.stall_count}번째, 끄려면 --stall-explore-s 0)", flush=True)
            if self.stall_left > 0:
                sample = True
                self.stall_left -= 1
        act = self.policy.predict(obs, sample=sample).astype(np.float64)
        grip_target = float(GRIP_LOW_RAD + 0.5 * (act[-1] + 1.0) * (GRIP_HIGH_RAD - GRIP_LOW_RAD))
        if self.action_mode == "ee_delta":
            ee_act, _, _, _ = self.kin.fk(q[:5])
            self.ee_cmd = np.clip(self.ee_cmd, ee_act - self.ee_max_lead, ee_act + self.ee_max_lead)
            self.ee_cmd = np.clip(self.ee_cmd + act[:3] * self.ee_delta_xyz, self.ee_ws_low, self.ee_ws_high)
            if self.ee_z_cmd_max > 0.0:
                self.ee_cmd[2] = min(float(self.ee_cmd[2]), self.ee_z_cmd_max)
            if self.near_base_slope > 0.0 and float(self.ee_cmd[0]) < self.near_base_x:
                # 학습 환경 EE_NEAR_BASE_*와 같은 작업 공간 제한: 로봇 바로 앞에서는 집게 명령 최저 높이를 올린다 (접힌 자세 IK 교착 방지)
                z_floor = float(self.ee_ws_low[2]) + self.near_base_slope * (self.near_base_x - float(self.ee_cmd[0]))
                self.ee_cmd[2] = max(float(self.ee_cmd[2]), min(z_floor, self.near_base_zmax))
            if self.carry_on and self.carry_z_min > 0.0:
                # 쥔 큐브 운반: 목표 근처가 아니면 먼저 들어 올리고, 집게 명령 높이를 운반 높이 이상으로 둔다 (CARRY_* 설명 참고)
                if float(np.linalg.norm(np.asarray(cube_xy, dtype=np.float64)[:2] - self.goal_center[:2])) > self.carry_release_r:
                    if self.carry_lift_left > 0 and float(ee_act[2]) < self.carry_z0 + CARRY_LIFT_M:
                        self.ee_cmd[:2] = self.carry_xy0
                        self.carry_lift_left -= 1
                    else:
                        self.carry_lift_left = 0
                    z_top = self.ee_z_cmd_max if self.ee_z_cmd_max > 0.0 else float(self.ee_ws_high[2])
                    self.ee_cmd[2] = max(float(self.ee_cmd[2]), min(self.carry_z_min, z_top))
            if self.sweep_z > 0.0 and not self.carry_on:
                self._sweep_guard(q, cube_xy, ee_act)
            self.pitch_cmd = float(np.clip(self.pitch_cmd + act[3] * self.ee_delta_pitch, self.ee_pitch_low, self.ee_pitch_high))
            q5_target, _ = self.kin.solve_ik(self.ee_cmd, self.pitch_cmd, q[:5], max_iters=10)
            self.q_target = np.clip(np.r_[q5_target, grip_target], self.q_low, self.q_high)
        else:
            q_base = np.clip(self.q_target[:5], q[:5] - self.joint_max_lead, q[:5] + self.joint_max_lead)
            q5_target = np.clip(q_base + act[:5] * self.joint_delta[:5], self.q_low[:5], self.q_high[:5])
            self.q_target = np.clip(np.r_[q5_target, grip_target], self.q_low, self.q_high)
        step_dt = (1.0 / self.hz) if dt is None else float(dt)
        max_delta = self.max_vel * step_dt
        # Explicit final hardware safety clamp (3rd layer alongside solve_ik and arm_io_node.py!)
        self.q_cmd = np.clip(self.q_cmd + np.clip(self.q_target - self.q_cmd, -max_delta, max_delta), self.q_low, self.q_high)
        self.prev_action = act.copy()
        return self.q_cmd.copy(), act


def run_ros2_live(args, ctrl: PolicyController, dry_run: bool = False) -> None:
    """Live 20 Hz closed-loop ROS 2 node matching week10/arm_io.py topics."""
    import rclpy
    from sensor_msgs.msg import JointState

    if not args.homography.exists():
        raise FileNotFoundError(
            f"호모그래피 파일이 없습니다: {args.homography}\n"
            "먼저 Step 4 (calibrate_arm_camera.py 또는 calibrate_homography.py)를 실행해 homography.json을 생성하세요."
        )

    hmap = HomographyMapper.load(args.homography)
    h_raw = json.loads(Path(args.homography).read_text(encoding="utf-8"))
    alpha, resid, n_pts = estimate_board_alignment(h_raw)
    if args.no_board_align:
        alpha = 0.0
        print("[CALIB] --no-board-align: 작업판 회전 보정을 끕니다.")
    elif n_pts < 3:
        print(f"[CALIB] 보정점이 {n_pts}개뿐이라 작업판 회전 보정을 하지 않습니다 (calibrate_arm_camera.py로 5점 보정 권장).")
    elif abs(alpha) > MAX_BOARD_ALIGN_RAD:
        raise ValueError(f"작업판 회전이 {np.degrees(-alpha):+.1f} deg로 너무 큽니다. 핸드아이 보정을 다시 하세요.")
    else:
        print(f"[CALIB] 작업판 회전 {np.degrees(-alpha):+.2f} deg (보정점 {n_pts}개) -> 가상 shoulder_pan 보정 {np.degrees(alpha):+.2f} deg, "
              f"남는 이동 ({resid[0]*1000:+.1f}, {resid[1]*1000:+.1f}) mm")
    ctrl.set_board_alignment(alpha)
    aim_mm = getattr(args, "aim_offset_mm", list(AIM_OFFSET_MM))
    ctrl.aim_offset[:2] = np.array(aim_mm, dtype=np.float64) * 1e-3
    ctrl.ee_z_cmd_max = max(0.0, float(getattr(args, "ee_z_max_mm", EE_CMD_Z_MAX_M * 1000.0))) * 1e-3
    ctrl.stall_explore_s = max(0.0, float(getattr(args, "stall_explore_s", STALL_EXPLORE_S)))
    if ctrl.stall_explore_s > 0.0 and ctrl.policy.log_std is None:
        print("[주의] actor_weights.npz에 표준편차 층(Wls)이 없어 멈춤 탐색을 쓸 수 없습니다 (항상 평균 행동).")
        ctrl.stall_explore_s = 0.0
    print(f"[CALIB] 멈춤 탐색: {'끔' if ctrl.stall_explore_s <= 0 else f'집게가 열린 채 {STALL_WINDOW_S:.0f}초 동안 {STALL_MOVE_M*1000:.0f} mm 안에 머물면 {ctrl.stall_explore_s:.0f}초 동안 정책 분포에서 행동을 뽑음'}")
    print(f"[CALIB] 정책 EE 명령 높이 상한: {'끔' if ctrl.ee_z_cmd_max <= 0 else f'{ctrl.ee_z_cmd_max*1000:.0f} mm'}")
    if np.any(ctrl.aim_offset != 0.0):
        print(f"[CALIB] 조준 보정: 정책에는 목표를 ({aim_mm[0]:+.1f}, {aim_mm[1]:+.1f}) mm 옮겨 보여 줍니다 "
              "(관절 정지 마찰 때문에 놓는 위치가 목표보다 앞(-x)·왼쪽(+y)으로 치우치는 것을 상쇄; 끄려면 --aim-offset-mm 0 0)")
    if "goal_center_robot_xy" in h_raw:
        g_robot = np.array(h_raw["goal_center_robot_xy"], dtype=np.float64)
        ctrl.goal_center[:2] = ctrl.to_virtual_xy(g_robot)
        print(f"[CALIB] goal_center: robot ({g_robot[0]*1000:.1f}, {g_robot[1]*1000:+.1f}) mm -> policy ({ctrl.goal_center[0]*1000:.1f}, {ctrl.goal_center[1]*1000:+.1f}) mm (sim 390.0, +0.0)")
    else:
        print(f"[CALIB] Using default goal_center_xy = ({ctrl.goal_center[0]*1000:.1f}, {ctrl.goal_center[1]*1000:+.1f}) mm")

    # 목표 영역을 카메라 화면에 그린다: 정책 좌표 -> 로봇 좌표 -> 호모그래피 역변환 (화면 픽셀)
    H_inv = np.linalg.inv(hmap.H) if hasattr(hmap, "H") else None

    def _robot_to_px(xy_robot: np.ndarray) -> np.ndarray:
        p = H_inv @ np.array([float(xy_robot[0]), float(xy_robot[1]), 1.0], dtype=np.float64)
        return p[:2] / p[2]

    goal_px = None
    goal_c_px = None
    if H_inv is not None:
        gc, gh = ctrl.goal_center[:2].copy(), ctrl.goal_half_width
        corners = [gc + np.array([sx * gh[0], sy * gh[1]]) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        goal_px = np.array([_robot_to_px(ctrl.from_virtual_xy(c)) for c in corners]).round().astype(np.int32)
        goal_c_px = _robot_to_px(ctrl.from_virtual_xy(gc))
        print(f"[GOAL] 목표 영역: 화면 중심 ({goal_c_px[0]:.0f}, {goal_c_px[1]:.0f}) px, 한 변 {2*gh[0]*1000:.0f} mm "
              "(영상·--show 화면에 분홍 사각형으로 표시)")

    yolo = None
    if not getattr(args, "no_yolo", False):
        try:
            from ultralytics import YOLO
            yolo = YOLO(str(args.yolo_model))
            yolo.predict(np.zeros((480, 640, 3), dtype=np.uint8), imgsz=640, conf=YOLO_CHECK_CONF, verbose=False)  # 첫 추론 준비
            print(f"[YOLO] {args.yolo_model.name} 준비 완료 (클래스 {yolo.names}). 처음 큐브 탐지는 YOLO로 하고, "
                  "YOLO 박스 안에서만 HSV로 중심을 보정합니다.")
        except Exception as exc:
            print(f"[ABORT] YOLO를 불러오지 못했습니다 ({type(exc).__name__}: {exc}).\n"
                  "        과제 공지에 따라 처음 큐브 탐지는 YOLO로 해야 하므로 실행하지 않습니다. "
                  "~/week7/.venv를 활성화했는지, --yolo-model 경로가 맞는지 확인하세요.")
            return
    else:
        print("[주의] --no-yolo: YOLO 없이 HSV만으로 큐브를 찾습니다. 과제 공지상 시험에서는 쓰면 안 되는 점검용 옵션입니다.")

    hsv_ranges, min_area = load_hsv_config(args.hsv_config)
    ws_bounds = ((0.18, 0.46), (-0.16, 0.16))
    opencv_det = OpenCVCubeDetector(hmap, plane_z=0.0, hsv_ranges=hsv_ranges, min_area_px=min_area, workspace_xy=ws_bounds)
    if args.detector == "opencv":
        detector = opencv_det
    elif args.detector == "yolo":
        detector = YoloHybridCubeDetector(args.yolo_model, hmap, plane_z=0.0, target_class=args.yolo_class, conf_thres=args.yolo_conf, workspace_xy=ws_bounds)
    else:
        detector = YoloHybridCubeDetector(args.yolo_model, hmap, plane_z=0.0, target_class=args.yolo_class, conf_thres=args.yolo_conf, refine_hsv=opencv_det, workspace_xy=ws_bounds)

    rclpy.init()
    node = rclpy.create_node("so101_rl_v4_runner")
    cam = TopCameraSource(
        args.camera,
        width=640,
        height=480,
        flip_method=args.flip_method,
        ros_node=node if args.camera.startswith("/") else None,
    )

    latest_q: np.ndarray | None = None
    latest_qd = np.zeros(6, dtype=np.float64)
    last_q_time: float | None = None

    def _on_js(msg: JointState):
        nonlocal latest_q, latest_qd, last_q_time
        idx = {n: i for i, n in enumerate(msg.name)}
        if not all(n in idx for n in ctrl.joint_names):
            return
        # Convert real encoder readings into the simulation joint convention used by the policy
        q_now = np.array([msg.position[idx[n]] for n in ctrl.joint_names], dtype=np.float64) - ctrl.real_minus_sim
        now = time.monotonic()
        if msg.velocity and len(msg.velocity) == len(msg.name):
            latest_qd = np.array([msg.velocity[idx[n]] for n in ctrl.joint_names], dtype=np.float64)
        elif latest_q is not None and last_q_time is not None and now - last_q_time > 1e-4:
            latest_qd = (q_now - latest_q) / (now - last_q_time)
        latest_q = q_now
        last_q_time = now

    sag_comp = bool(getattr(args, "sag_comp", SAG_COMP))
    print(f"[CALIB] 중력 처짐 보정: {'켬 (정책 명령의 lift/elbow/wrist_flex를 예상 처짐만큼 미리 빼서 보냄)' if sag_comp else '끔'}")
    js_depth = max(1, int(getattr(args, "js_queue_depth", JS_QUEUE_DEPTH)))
    node.create_subscription(JointState, "/real/joint_states", _on_js, js_depth)
    print(f"[CALIB] 관절 상태 구독 대기열 깊이 {js_depth}" + (" (가장 최근 관절값만 씀)" if js_depth == 1 else " (v11과 같음: 루프가 느리면 오래된 관절값을 볼 수 있음)"))
    pub = None if dry_run else node.create_publisher(JointState, "/joint_targets", 10)

    hw_lim = load_hw_limits(KIT, ctrl.joint_names)

    def _send_real(q_real: np.ndarray):
        if pub is None:
            return
        if not (REAL_SAFE_ROLL_RAD[0] <= q_real[4] <= REAL_SAFE_ROLL_RAD[1]):
            print(f"[SAFETY] wrist_roll {q_real[4]:+.3f} rad outside cable-safe range {REAL_SAFE_ROLL_RAD}; command NOT sent")
            return
        msg = JointState()
        msg.header.stamp = node.get_clock().now().to_msg()
        msg.name = ctrl.joint_names
        msg.position = [float(v) for v in q_real]
        pub.publish(msg)

    def _publish(q_cmd: np.ndarray):
        """정책 명령: 학습 관절 한계로 자른 뒤 실물 엔코더 기준으로 바꿔 보낸다."""
        q_out = np.asarray(q_cmd, dtype=np.float64).copy()
        if sag_comp:
            q_out[1:4] -= predicted_sag(q_out)
        _send_real(np.clip(q_out, ctrl.q_low, ctrl.q_high) + ctrl.real_minus_sim)

    def _publish_raw(q_sim: np.ndarray):
        """펴기/복귀 경로: 학습 한계 밖(접힌 자세)도 허용하고 arm_io_node 관절 한계 안으로만 자른다."""
        q_real = np.asarray(q_sim, dtype=np.float64) + ctrl.real_minus_sim
        if hw_lim is not None:
            q_real = np.clip(q_real, hw_lim[0], hw_lim[1])
        _send_real(q_real)

    stop_flag = False

    def _sig(_s, _f):
        nonlocal stop_flag
        stop_flag = True

    signal.signal(signal.SIGINT, _sig)

    print("Waiting for /real/joint_states (터미널 1에서 arm_io_node.py가 실행 중이어야 합니다) ...")
    while not stop_flag and latest_q is None:
        rclpy.spin_once(node, timeout_sec=0.05)
    if stop_flag or latest_q is None:
        cam.release(); node.destroy_node(); rclpy.shutdown(); return
    roll_real = float(latest_q[4] + ctrl.real_minus_sim[4])
    if not (REAL_SAFE_ROLL_RAD[0] - 0.05 <= roll_real <= REAL_SAFE_ROLL_RAD[1] + 0.05):
        print(f"[ABORT] 현재 wrist_roll={roll_real:+.3f} rad가 카메라 선 안전 구간 {REAL_SAFE_ROLL_RAD} 밖입니다. "
              "토크 OFF 상태에서 손으로 손목을 양수 구간(약 +1.6 rad, 두 턱 수평)으로 돌려 놓고 다시 실행하세요.")
        cam.release(); node.destroy_node(); rclpy.shutdown(); return

    dt = 1.0 / ctrl.hz
    ready_q = np.array(ctrl.ctrl["ready_rad"], dtype=np.float64)
    q_home = latest_q.copy()
    folded = bool(q_home[1] < FOLDED_LIFT_RAD)
    print(f"[HOME] 시작 자세(시뮬 기준) {np.round(q_home, 3)} -> {'접힌 자세' if folded else '접힌 자세가 아님'}")
    if not folded:
        print(f"  [주의] shoulder_lift={q_home[1]:+.2f} rad. 규정 시작 자세는 팔을 접은 상태입니다(shoulder_lift < {FOLDED_LIFT_RAD}).")
    # 조교 답변(12-10 Q1·Q2): 정책이 완전히 접은 자세에서 직접 펴는 조가 정성평가가 가장 좋다 -> 이 모델은 [UNFOLD] 없이 접힌 자세에서 바로 정책을 시작한다
    policy_unfold = str(ctrl.manifest.get("start_mode", "ready")) == "folded"
    if policy_unfold:
        out_lim = np.maximum(ctrl.q_low - q_home, q_home - ctrl.q_high)
        if float(np.max(out_lim[:5])) > 0.15:
            j = int(np.argmax(out_lim[:5]))
            print(f"[ABORT] 시작 자세의 {ctrl.joint_names[j]}={q_home[j]:+.2f} rad가 정책 관절 범위 [{ctrl.q_low[j]:+.2f}, {ctrl.q_high[j]:+.2f}] 밖입니다. "
                  "토크 OFF 상태에서 팔을 평소처럼 완전히 접어 두고 다시 실행하세요.")
            cam.release(); node.destroy_node(); rclpy.shutdown(); return
        off = np.maximum(FOLD_TRAIN_LOW - q_home, q_home - FOLD_TRAIN_HIGH)
        bad = [f"{ctrl.joint_names[j]} {q_home[j]:+.2f} (학습 범위 {FOLD_TRAIN_LOW[j]:+.2f}~{FOLD_TRAIN_HIGH[j]:+.2f})" for j in range(6) if off[j] > 0.05]
        print("[HOME] 이 모델은 접힌 자세에서 정책이 직접 팔을 폅니다 ([UNFOLD] 없음)."
              + (f" [주의] 학습한 접힌 자세 범위와 다른 관절: {', '.join(bad)}" if bad else " 시작 자세가 학습 범위 안입니다."))
    unfold_path, unfold_kind, unfold_zmin = plan_unfold(q_home, ready_q, ctrl.kin, ctrl.hz)
    zmin_str = f"{unfold_zmin*1000:.0f} mm" if np.isfinite(unfold_zmin) else "구역 진입 없음"
    print(f"[PLAN] 준비 자세까지 {unfold_kind} 경로 {len(unfold_path)*dt:.1f}s | 큐브 구역 위 집게 최저 높이 {zmin_str}")
    if unfold_zmin < UNFOLD_ABORT_Z_M:
        print("[ABORT] 펼치는 경로가 큐브 구역에서 너무 낮습니다. 토크 OFF 상태에서 팔을 완전히 접어 두고 다시 실행하세요.")
        cam.release(); node.destroy_node(); rclpy.shutdown(); return

    last_valid_xy: np.ndarray | None = None
    hold_state = {"on": False}
    run_dur = min(args.duration, 10.0) if dry_run else args.duration

    # Trial logger (video MP4 + CSV telemetry): 큐브 확인 -> 펼치기 -> RL -> 복귀 전체를 기록
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = KIT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    tag = "dryrun" if dry_run else "trial"
    csv_path = log_dir / f"{tag}_{ts}.csv"
    mp4_path = log_dir / f"{tag}_{ts}.mp4"
    csv_file = csv_path.open("w", newline="", encoding="utf-8") if not args.no_record else None
    csv_writer = csv.writer(csv_file) if csv_file is not None else None
    if csv_writer is not None:
        csv_writer.writerow(["t_s", "phase", "det_valid", "det_area", "det_used", "cube_x_mm", "cube_y_mm",
                             "ee_x_mm", "ee_y_mm", "ee_z_mm",
                             "q0", "q1", "q2", "q3", "q4", "q5", "cmd0", "cmd1", "cmd2", "cmd3", "cmd4", "cmd5", "loop_ms", "hold"])
    vid_writer = None
    if not args.no_record:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        vid_writer = cv2.VideoWriter(str(mp4_path), fourcc, ctrl.hz, (640, 480))
    t_start = time.monotonic()

    def _log(phase: str, bgr, det, det_used: bool, q_cmd: np.ndarray, loop_ms: float) -> None:
        nonlocal stop_flag
        elapsed = time.monotonic() - t_start
        q_now = latest_q if latest_q is not None else q_cmd
        ee_xyz, _, _, _ = ctrl.kin.fk(q_now[:5])
        det_valid = bool(det is not None and det.valid)
        if csv_writer is not None:
            cx = last_valid_xy[0] * 1000.0 if last_valid_xy is not None else float("nan")
            cy = last_valid_xy[1] * 1000.0 if last_valid_xy is not None else float("nan")
            csv_writer.writerow([
                round(elapsed, 3), phase, int(det_valid), round(float(det.area_px), 1) if det is not None else 0.0, int(det_used),
                round(cx, 2), round(cy, 2),
                round(ee_xyz[0]*1000, 2), round(ee_xyz[1]*1000, 2), round(ee_xyz[2]*1000, 2),
                *[round(float(v), 4) for v in q_now],
                *[round(float(v), 4) for v in q_cmd],
                round(loop_ms, 2),
                int(hold_state["on"]),
            ])
        if bgr is not None and (vid_writer is not None or args.show):
            vis = bgr.copy()
            if goal_px is not None:
                cv2.polylines(vis, [goal_px.reshape(-1, 1, 2)], True, GOAL_DRAW_BGR, 2)
                cv2.drawMarker(vis, (int(round(goal_c_px[0])), int(round(goal_c_px[1]))), GOAL_DRAW_BGR, cv2.MARKER_CROSS, 12, 2)
                cv2.putText(vis, "GOAL", (int(goal_px[:, 0].min()), int(goal_px[:, 1].min()) - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, GOAL_DRAW_BGR, 2)
            if hold_state["on"] and H_inv is not None and last_valid_xy is not None:
                hp = _robot_to_px(ctrl.from_virtual_xy(last_valid_xy))
                cv2.circle(vis, (int(round(hp[0])), int(round(hp[1]))), 9, (255, 255, 0), 2)
            if det_valid:
                cv2.circle(vis, (int(det.uv_px[0]), int(det.uv_px[1])), 7, (0, 255, 0) if det_used else (0, 0, 255), 2)
            c_str = f"({last_valid_xy[0]*1000:.0f},{last_valid_xy[1]*1000:+.0f})mm" if last_valid_xy is not None else "NONE"
            cv2.putText(vis, f"{'DRY-RUN' if dry_run else 'V4 LIVE'} | {phase} | t={elapsed:5.2f}s | cube={c_str}",
                        (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 255), 2)
            cv2.putText(vis, f"ee=({ee_xyz[0]*1000:.0f},{ee_xyz[1]*1000:+.0f},{ee_xyz[2]*1000:.0f})mm jaw={q_now[5]:.2f} det={int(det_valid)}{' HOLD(FK)' if hold_state['on'] else ''}",
                        (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 255, 200), 1)
            if vid_writer is not None:
                vid_writer.write(vis)
            if args.show:
                cv2.imshow("V4 Jetson Live", vis)
                if cv2.waitKey(1) & 0xFF == 27:
                    stop_flag = True

    def _grab():
        ok, bgr = cam.read()
        if not ok or bgr is None:
            return None, None
        return bgr, detector.detect(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

    # 조교 답변(12-10 Q8): 정책 중 HSV 탐색도 YOLO 박스 안으로 제한해야 한다 -> YOLO를 불러왔으면 항상 YOLO 추적 (--yolo-track은 예전 명령 호환용)
    yolo_track = yolo is not None
    yt_sync_every = int(getattr(args, "yolo_track_sync_every", 0) or 0)
    yt = {"cubes": [], "t": -1.0e9, "frame": None, "t_frame": 0.0, "n": 0, "k": 0}
    yt_lock = threading.Lock()
    yt_wake = threading.Event()
    yt_stop = threading.Event()
    no_det = lambda: CubeDetection(np.zeros(2, dtype=np.float64), np.zeros(2, dtype=np.float64), False, 0.0, 0.0)

    def _yolo_track_worker():
        while not yt_stop.is_set():
            if not yt_wake.wait(0.1):
                continue
            yt_wake.clear()
            with yt_lock:
                bgr_w, t_frame = yt["frame"], yt["t_frame"]
                yt["frame"] = None
            if bgr_w is None:
                continue
            try:
                cubes_w = _yolo_cubes(bgr_w)
            except Exception as exc:  # 추론 실패는 그 프레임만 버린다
                print(f"  [YOLO] 추적 추론 실패 ({type(exc).__name__}: {exc})", flush=True)
                continue
            with yt_lock:
                yt["cubes"], yt["t"] = cubes_w, t_frame
                yt["n"] += 1

    def _grab_track():
        """--yolo-track: 최근 YOLO 큐브 박스(마지막 큐브 위치에서 YOLO_TRACK_NEAR_M 안) 안에서만 HSV로 위치를 찾는다."""
        ok, bgr = cam.read()
        if not ok or bgr is None:
            return None, None
        now = time.monotonic()
        if yt_sync_every > 0:  # 점검용 동기 모드: N장마다 제어 루프 안에서 YOLO를 돌린다
            yt["k"] += 1
            if (yt["k"] - 1) % yt_sync_every == 0:
                yt["cubes"], yt["t"] = _yolo_cubes(bgr), now
                yt["n"] += 1
        else:
            with yt_lock:
                yt["frame"], yt["t_frame"] = bgr, now
            yt_wake.set()
        with yt_lock:
            cubes, t_box = list(yt["cubes"]), yt["t"]
        if now - t_box > YOLO_TRACK_MAX_AGE_S or not cubes or last_valid_xy is None:
            return bgr, no_det()
        near = [c for c in cubes if float(np.linalg.norm(c[2] - last_valid_xy)) < YOLO_TRACK_NEAR_M]
        if not near:
            return bgr, no_det()
        _conf, _name, _xy, (x1, y1, x2, y2) = min(near, key=lambda c: float(np.linalg.norm(c[2] - last_valid_xy)))
        pw, ph = YOLO_BOX_PAD * (x2 - x1), YOLO_BOX_PAD * (y2 - y1)
        roi = (int(np.floor(x1 - pw)), int(np.floor(y1 - ph)), int(np.ceil(x2 + pw)), int(np.ceil(y2 + ph)))
        return bgr, opencv_det.detect(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), roi_xyxy=roi)

    def _observe(timeout_s: float):
        """팔이 접힌 상태에서 큐브를 연속 OBSERVE_FRAMES 프레임 안정적으로 검출하면 (xy, 면적)을 확정한다."""
        hist: list = []
        t0 = time.monotonic()
        while not stop_flag and time.monotonic() - t0 < timeout_s:
            t_loop = time.monotonic()
            rclpy.spin_once(node, timeout_sec=0.002)
            bgr, det = _grab()
            if bgr is None:
                continue
            hist.append((ctrl.to_virtual_xy(det.xy_m), float(det.area_px)) if det.valid else None)
            _log("observe", bgr, det, False, latest_q.copy(), (time.monotonic() - t_loop) * 1000.0)
            recent = hist[-OBSERVE_FRAMES:]
            if len(recent) == OBSERVE_FRAMES and all(r is not None for r in recent):
                xy = np.array([r[0] for r in recent])
                med = np.median(xy, axis=0)
                if float(np.max(np.linalg.norm(xy - med, axis=1))) < OBSERVE_SPREAD_M:
                    return med, float(np.median([r[1] for r in recent]))
            rem = dt - (time.monotonic() - t_loop)
            if rem > 0:
                time.sleep(rem)
        return None, None

    def _run_path(path: list[np.ndarray], phase: str) -> bool:
        for q in path:
            if stop_flag:
                return False
            t_loop = time.monotonic()
            _publish_raw(q)
            rclpy.spin_once(node, timeout_sec=0.002)
            ok_f, bgr = cam.read()  # 펴기·복귀 중에는 큐브를 검출하지 않고 영상만 기록한다
            _log(phase, bgr if ok_f else None, None, False, q, (time.monotonic() - t_loop) * 1000.0)
            rem = dt - (time.monotonic() - t_loop)
            if rem > 0:
                time.sleep(rem)
        t0 = time.monotonic()
        while not stop_flag and time.monotonic() - t0 < 2.0:
            rclpy.spin_once(node, timeout_sec=0.02)
            if float(np.max(np.abs(latest_q[:5] - path[-1][:5]))) < SETTLE_TOL_RAD:
                break
        err = float(np.max(np.abs(latest_q[:5] - path[-1][:5])))
        if err >= SETTLE_TOL_RAD:
            print(f"  [주의] {phase}: 목표 자세와 최대 {err:.3f} rad 차이가 남은 채로 다음 단계로 넘어갑니다.")
        return not stop_flag

    def _yolo_cubes(bgr) -> list:
        """YOLO 큐브 박스 -> [(conf, 이름, 정책 좌표 xy, (x1, y1, x2, y2))]."""
        res = yolo.predict(bgr, imgsz=640, conf=YOLO_CHECK_CONF, verbose=False)
        out = []
        if not res or res[0].boxes is None or len(res[0].boxes) == 0:
            return out
        b = res[0].boxes
        for cid, conf, box in zip(b.cls.cpu().numpy().astype(int), b.conf.cpu().numpy(), b.xyxy.cpu().numpy()):
            name = str(yolo.names[int(cid)])
            if not name.startswith("cube"):
                continue
            x1, y1, x2, y2 = (float(v) for v in box)
            xy_v = ctrl.to_virtual_xy(hmap.pixel_to_plane_xy(np.array([0.5 * (x1 + x2), 0.5 * (y1 + y2)])))
            out.append((float(conf), name, xy_v, (x1, y1, x2, y2)))
        return out

    def _draw_yolo(bgr, cubes: list, ok_fn):
        vis = bgr.copy()
        for conf, name, xy_v, (x1, y1, x2, y2) in cubes:
            col = (0, 255, 255) if ok_fn(conf, xy_v) else (128, 128, 128)
            cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), col, 2)
            cv2.putText(vis, f"YOLO {name} {conf:.2f}", (int(x1), max(12, int(y1) - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
        return vis

    def _observe_yolo(timeout_s: float):
        """처음 큐브 탐지 (팔을 접은 상태): YOLO가 시작 구역 안에서 찾은 큐브 박스(신뢰도 YOLO_LATCH_CONF 이상) 안에서만
        HSV로 큐브 윗면 중심을 보정한다. 연속 OBSERVE_FRAMES장이 같은 자리면 확정한다.
        반환: (정책 좌표 xy, HSV 면적 또는 None, (YOLO 클래스 이름, 신뢰도, 보정 중심과 YOLO 박스 중심의 차이 m))."""
        (xl, xh), (yl, yh) = START_ZONE_XY
        in_zone = lambda conf, xy: conf >= YOLO_LATCH_CONF and xl <= xy[0] <= xh and yl <= xy[1] <= yh
        hist: list = []
        t0 = time.monotonic()
        while not stop_flag and time.monotonic() - t0 < timeout_s:
            t_loop = time.monotonic()
            rclpy.spin_once(node, timeout_sec=0.002)
            ok, bgr = cam.read()
            if not ok or bgr is None:
                continue
            cubes = _yolo_cubes(bgr)
            good = [c for c in cubes if in_zone(c[0], c[2])]
            vis = _draw_yolo(bgr, cubes, in_zone)
            entry = None
            if good:
                conf, name, xy_y, (x1, y1, x2, y2) = max(good, key=lambda c: c[0])
                pw, ph = YOLO_BOX_PAD * (x2 - x1), YOLO_BOX_PAD * (y2 - y1)
                roi = (int(np.floor(x1 - pw)), int(np.floor(y1 - ph)), int(np.ceil(x2 + pw)), int(np.ceil(y2 + ph)))
                sub = opencv_det.detect(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), roi_xyxy=roi)
                xy_h = ctrl.to_virtual_xy(sub.xy_m) if sub.valid else None
                if xy_h is not None and float(np.linalg.norm(xy_h - xy_y)) < YOLO_MATCH_M:
                    entry = (xy_y, xy_h, float(sub.area_px), name, conf)
                    cv2.circle(vis, (int(sub.uv_px[0]), int(sub.uv_px[1])), 5, (0, 255, 0), 2)
                else:
                    entry = (xy_y, None, None, name, conf)
            hist.append(entry)
            _log("observe", vis, None, False, latest_q.copy(), (time.monotonic() - t_loop) * 1000.0)
            recent = hist[-OBSERVE_FRAMES:]
            if len(recent) == OBSERVE_FRAMES and all(r is not None for r in recent):
                refined = all(r[1] is not None for r in recent)
                xy = np.array([r[1] if refined else r[0] for r in recent])
                med = np.median(xy, axis=0)
                if float(np.max(np.linalg.norm(xy - med, axis=1))) < OBSERVE_SPREAD_M:
                    yolo_med = np.median(np.array([r[0] for r in recent]), axis=0)
                    info = (recent[-1][3], float(np.median([r[4] for r in recent])), float(np.linalg.norm(med - yolo_med)))
                    area = float(np.median([r[2] for r in recent])) if refined else None
                    return med, area, info
            rem = dt - (time.monotonic() - t_loop)
            if rem > 0:
                time.sleep(rem)
        return None, None, None

    try:
        if dry_run:
            print("\n[DRY-RUN] 토크 OFF 안전 점검 모드 (/joint_targets를 발행하지 않고 큐브 확인과 추론만 확인합니다) ...")
        elif not args.auto_start:
            input("\n[확인] 팔이 접힌 상태이고, 큐브를 작업 영역에 놓고, 토크가 ON이면 Enter "
                  "(큐브 확인 -> 준비 자세로 펴기 -> RL 추론, 중단: Ctrl+C) ...")
        t_start = time.monotonic()

        # 1) 접힌 자세에서 큐브 위치 확정 (팔이 카메라를 가리지 않는 상태)
        by_yolo = False
        if yolo is not None:
            print("[OBSERVE] 팔을 접은 채로 YOLO로 큐브를 찾습니다 ...")
            cube_xy0, ref_area, yinfo = _observe_yolo(OBSERVE_TIMEOUT_S)
            if cube_xy0 is not None:
                if ref_area is None:
                    by_yolo = True
                    ref_area = float("inf")  # HSV 면적 기준이 없으므로, 쥐기 전에는 YOLO로 확정한 위치를 유지한다
                    print(f"[YOLO] {yinfo[0]} (신뢰도 {yinfo[1]:.2f}): 박스 안에서 HSV 중심을 찾지 못해 YOLO 박스 중심을 씁니다 "
                          "(조명·그림자, HSV 설정 확인 권장).")
                else:
                    print(f"[YOLO] {yinfo[0]} (신뢰도 {yinfo[1]:.2f}) 탐지, 박스 안 HSV로 중심 보정 (YOLO 박스 중심과 {yinfo[2]*1000:.1f} mm 차이)")
        else:
            print("[OBSERVE] 팔을 접은 채로 HSV로 큐브 위치를 확인합니다 (--no-yolo 점검 모드) ...")
            cube_xy0, ref_area = _observe(OBSERVE_TIMEOUT_S)
        if cube_xy0 is None:
            if not stop_flag:
                print(f"[ABORT] {OBSERVE_TIMEOUT_S:.0f}초 동안 큐브를 안정적으로 찾지 못했습니다. "
                      + ("YOLO 신뢰도(test_camera_and_detector.py --detector yolo), 조명, 큐브 위치(시작 구역 안)를 확인하세요."
                         if yolo is not None else "HSV 설정(test_camera_and_detector.py), 조명, 큐브 위치(작업 영역 안)를 확인하세요."))
            return
        last_valid_xy = cube_xy0.copy()
        print(f"[OBSERVE] 큐브 ({cube_xy0[0]*1000:.1f}, {cube_xy0[1]*1000:+.1f}) mm, 면적 {ref_area:.0f} px 확정"
              + ((" (YOLO 박스 중심)" if by_yolo else " (YOLO 탐지 + 박스 안 HSV 보정)") if yolo is not None else " (HSV, 점검 모드)"))
        if by_yolo:
            print("[YOLO] 쥐기 전까지 이 위치를 쓰고 (준비 자세에서 HSV가 같은 큐브를 다시 찾으면 HSV로 갱신), 쥔 뒤에는 집게 FK로 추적합니다.")

        # 1-1) 오른쪽(-y) 가장자리 큐브: 장면을 어깨 회전축 중심으로 더 돌려 정책에는 큐브가 덜 가장자리에 있는 것처럼 보여 준다.
        #      조교 답변(12-10): 검출한 큐브 위치에 따라 준비 자세나 펴는 경로를 바꾸면 부정행위다. 그래서 회전각만 여기서 정하고,
        #      펴기는 항상 같은 실제 경로로 한 뒤 정책 좌표 변환으로만 적용한다 (정책이 보는 시작 shoulder_pan = 준비 자세 - 회전각).
        alpha_base = ctrl.board_alpha
        edge_max_deg = max(0.0, float(getattr(args, "edge_rot_max_deg", np.degrees(EDGE_ROT_MAX_RAD))))
        if policy_unfold and not bool(ctrl.manifest.get("virt_edge", False)):
            edge_max_deg = 0.0  # 가장자리 회전 없이 학습한 모델
        _edge_far_deg = max(0.0, float(getattr(args, "edge_rot_far_max_deg", np.degrees(EDGE_ROT_FAR_MAX_RAD))))
        if edge_max_deg > 0.0 and _edge_far_deg > edge_max_deg and float(cube_xy0[0]) >= EDGE_ROT_FAR_X_M:
            edge_max_deg = _edge_far_deg  # 먼 쪽 큐브: 회전 상한을 키움 (학습 환경 VIRT_MAX_FAR과 같은 규칙)
        edge_vr = edge_rotation_rad(cube_xy0, float(getattr(args, "edge_rot_target_y_mm", EDGE_ROT_TARGET_Y_M * 1000.0)) * 1e-3,
                                    np.deg2rad(edge_max_deg))

        # 2) 준비 자세로 펴기
        if policy_unfold:
            print("[UNFOLD] 생략: 이 모델은 접힌 자세에서 정책이 직접 팔을 펴도록 학습했습니다 (시작부터 모든 관절 명령을 정책이 정함).")
        elif dry_run:
            print(f"[DRY-RUN] 펴기 동작은 생략합니다 (계획: {unfold_kind}, {len(unfold_path)*dt:.1f}s).")
        else:
            print(f"[UNFOLD] 준비 자세로 펴는 중 ({len(unfold_path)*dt:.1f}s) ...")
            if not _run_path(unfold_path, "unfold"):
                return

        # 2-1) 가장자리 회전 적용 (좌표 변환만: 큐브·목표는 실제 위치 그대로, 정책 좌표와 shoulder_pan 기준만 바뀜)
        if edge_vr > 0.0:
            cube_real = ctrl.from_virtual_xy(cube_xy0)
            goal_real = ctrl.from_virtual_xy(ctrl.goal_center[:2])
            ctrl.set_board_alignment(alpha_base + edge_vr)
            # 정책 관절 = 실제 관절 - real_minus_sim 이므로 shoulder_pan의 정책 각도는 edge_vr만큼 줄어든다
            latest_q = latest_q.copy()
            latest_q[0] -= edge_vr
            cube_xy0 = ctrl.to_virtual_xy(cube_real)
            last_valid_xy = cube_xy0.copy()
            ctrl.goal_center[:2] = ctrl.to_virtual_xy(goal_real)
            print(f"[EDGE] 큐브가 오른쪽 가장자리에 있어 정책 좌표를 {np.degrees(edge_vr):+.2f} deg 돌립니다 (준비 자세·펴기 경로는 그대로): 정책 좌표 큐브 "
                  f"({cube_xy0[0]*1000:.1f}, {cube_xy0[1]*1000:+.1f}) mm, 목표 ({ctrl.goal_center[0]*1000:.1f}, "
                  f"{ctrl.goal_center[1]*1000:+.1f}) mm (끄려면 --edge-rot-max-deg 0)")

        # 3) RL 추론
        ctrl.reset_state(latest_q.copy())
        t_policy = time.monotonic()
        # 규정 시간은 시작 신호(Enter)부터 잰다: 확인·펴기에 쓴 시간을 빼고 남은 시간만 정책을 돌린다 (드라이런은 정책 시작부터)
        t_deadline = (t_policy + run_dur) if dry_run else (t_start + run_dur)
        print(f"[START] V4 48D RL loop ({'DRY-RUN' if dry_run else 'LIVE ROS2'} | 20 Hz | 정책 {max(0.0, t_deadline - t_policy):.1f}s"
              f"{'' if dry_run else f' (시작 신호부터 {run_dur:.0f}s까지)'} | detector={args.detector}"
              f"{' + YOLO 추적' if yolo_track else ''}) ...")
        if yolo_track and yt_sync_every <= 0:
            threading.Thread(target=_yolo_track_worker, daemon=True).start()
        step_idx = 0
        hold_steps = 0
        release_steps = 0
        was_holding = False
        hold_cnt = 0
        hold_enter_steps = max(1, int(round(HOLD_ENTER_S * ctrl.hz)))
        hold_state["on"] = False
        q_cmd_prev = latest_q.copy()
        yolo_ref = [] if by_yolo else None
        success_shrink = max(0.0, float(getattr(args, "success_shrink_mm", SUCCESS_SHRINK_M * 1000.0))) * 1e-3
        area_gate = float(getattr(args, "area_gate", AREA_GATE_RATIO))
        ctrl.carry_z_min = max(0.0, float(getattr(args, "carry_z_min_mm", CARRY_Z_MIN_M * 1000.0))) * 1e-3
        ctrl.carry_release_r = max(0.0, float(getattr(args, "carry_release_r_mm", CARRY_RELEASE_R_M * 1000.0))) * 1e-3
        ctrl.carry_on = False
        ctrl.sweep_z = max(0.0, float(getattr(args, "sweep_z_mm", SWEEP_Z_M * 1000.0))) * 1e-3
        ctrl.sweep_on, ctrl.sweep_block, ctrl.sweep_steps, ctrl.sweep_count = False, False, 0, 0
        print(f"[CALIB] 옆으로 쓸기 방지: {'끔' if ctrl.sweep_z <= 0 else f'열린 턱 중점이 큐브와 옆으로 {SWEEP_ON_M*1000:.0f} mm 넘게 어긋나면 집게 높이 {ctrl.sweep_z*1000:.0f} mm 이상에서 맞춘 뒤 내려감'}", flush=True)
        ctrl.cube_offset = np.array(getattr(args, "cube_offset_mm", [0.0, 0.0]), dtype=np.float64) * 1e-3
        if np.any(ctrl.cube_offset != 0.0):
            print(f"[CALIB] 큐브 위치 일괄 보정: 쥐기 전 카메라 큐브 위치를 정책에 ({ctrl.cube_offset[0]*1000:+.1f}, {ctrl.cube_offset[1]*1000:+.1f}) mm 옮겨 보여 줍니다", flush=True)
        print(f"[CALIB] 쥔 큐브 운반: {'끔' if ctrl.carry_z_min <= 0 else f'큐브가 {CARRY_LIFT_M*1000:.0f} mm 뜰 때까지 수평 이동 묶기(최대 {CARRY_LIFT_MAX_S:.1f}s), 목표 {ctrl.carry_release_r*1000:.0f} mm 밖에서는 집게 높이 {ctrl.carry_z_min*1000:.0f} mm 이상'}", flush=True)
        slip_restore_s = max(0.0, float(getattr(args, "slip_restore_s", SLIP_RESTORE_S)))
        print(f"[CALIB] 가림 처리: 쥐기 전 검출 면적이 기준의 {area_gate*100:.0f}% 미만이면 위치를 갱신하지 않음, "
              f"빈 집게 복구 {'끔' if slip_restore_s <= 0 else f'{slip_restore_s:.1f}s 안에 빠지면 쥐기 전 위치로'}", flush=True)
        dt_mode = str(getattr(args, "loop_dt", LOOP_DT_MODE_DEFAULT))
        real_dt = dt_mode in ("real", "hybrid")
        t_loop_prev = None
        print(f"[CALIB] 관절 속도 제한 주기: {'실제 루프 주기 (' + format(dt * 1000, '.0f') + '~' + format(LOOP_DT_MAX_S * 1000, '.0f') + ' ms)' + (', 큐브가 목표 ' + format(LOOP_DT_NEAR_GOAL_M * 1000, '.0f') + ' mm 안이면 고정 ' + format(dt * 1000, '.0f') + ' ms' if dt_mode == 'hybrid' else '') if real_dt else '고정 ' + format(dt * 1000, '.0f') + ' ms'}", flush=True)
        while not stop_flag and time.monotonic() < t_deadline:
            t_loop = time.monotonic()
            step_dt = float(np.clip(t_loop - t_loop_prev, dt, LOOP_DT_MAX_S)) if (real_dt and t_loop_prev is not None) else dt
            if dt_mode == "hybrid" and last_valid_xy is not None and float(np.linalg.norm(last_valid_xy - ctrl.goal_center[:2])) <= LOOP_DT_NEAR_GOAL_M:
                step_dt = dt  # 목표 근처(놓기): 한 걸음당 관절 움직임을 학습 때와 같게
            t_loop_prev = t_loop
            rclpy.spin_once(node, timeout_sec=0.005)
            bgr, det = _grab_track() if yolo_track else _grab()
            det_used = False
            # 쥔 큐브 추적: 닫는 명령인데 턱이 큐브에 막혀 멈춰 있으면 쥔 것으로 보고, 큐브 위치를 집게 FK로 계산한다
            q_h = latest_q.copy()
            jaw = float(q_h[5])
            c_hold, xy_hold = held_cube_obs_xy(ctrl.kin, q_h)
            if not hold_state["on"]:
                blocked = HOLD_JAW_MIN_RAD <= jaw <= HOLD_JAW_MAX_RAD and q_cmd_prev[5] <= jaw - 0.03
                near = float(np.linalg.norm(c_hold[:2] - last_valid_xy)) < HOLD_NEAR_M and float(c_hold[2]) < HOLD_MAX_Z_M
                hold_cnt = hold_cnt + 1 if (blocked and near) else 0
                if hold_cnt >= hold_enter_steps:
                    hold_state["on"] = True
                    hold_state["pre_xy"] = last_valid_xy.copy()
                    ctrl.carry_begin(q_h)
                    hold_state["t_on"] = time.monotonic()
                    hold_state["jaw_ref"] = jaw
                    hold_state["c_firm"] = c_hold.copy()
                    print(f"[HOLD] 큐브를 쥐었습니다 (턱 {jaw:.2f} rad, t={time.monotonic() - t_policy:.1f}s). "
                          "놓을 때까지 큐브 위치를 집게 FK로 추적합니다.", flush=True)
            elif jaw < HOLD_JAW_MIN_RAD or jaw > JAW_HOLD_RAD:
                hold_state["on"] = False
                hold_cnt = 0
                why = "턱이 끝까지 닫힘 = 큐브가 빠짐" if jaw < HOLD_JAW_MIN_RAD else "턱이 열림 = 놓음"
                print(f"[HOLD] 해제 ({why}, 턱 {jaw:.2f} rad, t={time.monotonic() - t_policy:.1f}s). 카메라 검출로 돌아갑니다.", flush=True)
                pre_xy = hold_state.get("pre_xy")
                if (jaw < HOLD_JAW_MIN_RAD and slip_restore_s > 0.0 and pre_xy is not None
                        and time.monotonic() - hold_state.get("t_on", 0.0) <= slip_restore_s
                        and float(np.linalg.norm(c_hold[:2] - pre_xy)) <= SLIP_RESTORE_NEAR_M):
                    last_valid_xy = pre_xy.copy()
                    print(f"[HOLD] 쥐자마자 빠짐: 큐브 위치를 쥐기 전 카메라 위치 ({pre_xy[0]*1000:.1f}, {pre_xy[1]*1000:+.1f}) mm로 되돌립니다.", flush=True)
            if hold_state["on"]:
                if jaw <= hold_state["jaw_ref"] + HOLD_FIRM_RAD:  # 아직 꽉 쥔 상태: 집게 FK를 따라감
                    hold_state["jaw_ref"] = min(hold_state["jaw_ref"], jaw)
                    hold_state["c_firm"] = c_hold.copy()
                    last_valid_xy = xy_hold.copy()
                else:  # 턱이 열리기 시작함 = 놓음: 큐브는 그 자리 아래 작업판에 떨어지므로 시차 없는 위치에 고정
                    last_valid_xy = hold_state["c_firm"][:2].copy()
            elif det is not None and det.valid:
                xy_v = ctrl.to_virtual_xy(det.xy_m)
                if yolo_ref is not None and np.linalg.norm(xy_v - last_valid_xy) < YOLO_MATCH_M:
                    yolo_ref.append(float(det.area_px))
                    ref_area = max(yolo_ref)  # 모으는 즉시 기준으로 써서 HSV 갱신을 바로 시작한다
                # 팔에 일부 가린 검출은 중심이 밀리므로 (12-08 실물 10~25 mm) 쥐지 않은 동안에는 항상 면적으로 거른다
                if det.area_px >= area_gate * ref_area and np.linalg.norm(xy_v - last_valid_xy) < 0.08:
                    last_valid_xy = xy_v.copy()
                    det_used = True

            if yolo_ref is not None and time.monotonic() - t_policy >= YOLO_REF_S:
                if yolo_ref:
                    print(f"[YOLO] 준비 자세에서 HSV가 큐브를 다시 찾았습니다 ({len(yolo_ref)}장, 면적 기준 {ref_area:.0f} px). 이제 HSV로 위치를 갱신합니다.", flush=True)
                else:
                    print("[YOLO] 준비 자세에서도 HSV가 큐브를 찾지 못해, 쥘 때까지 YOLO로 확정한 위치를 씁니다.", flush=True)
                yolo_ref = None

            ctrl.carry_on = bool(hold_state["on"])
            q_cmd, _ = ctrl.step(latest_q, latest_qd, last_valid_xy, dt=step_dt)
            q_cmd_prev = q_cmd.copy()
            if hold_state["on"] and not args.no_grip_cap:
                # 쥔 동안에는 집게를 실제 턱 각도보다 GRIP_SQUEEZE_MAX_RAD 이상 더 닫으라고 하지 않는다 (서보 과부하 방지)
                q_cmd = q_cmd.copy()
                q_cmd[5] = max(float(q_cmd[5]), float(latest_q[5]) - GRIP_SQUEEZE_MAX_RAD)
            _publish(q_cmd)
            loop_ms = (time.monotonic() - t_loop) * 1000.0
            if step_idx % 10 == 0:
                ee_xyz, _, _, _ = ctrl.kin.fk(latest_q[:5])
                print(
                    f"  t={time.monotonic() - t_policy:5.2f}s | cube=({last_valid_xy[0]*1000:5.1f},{last_valid_xy[1]*1000:+5.1f})mm "
                    f"det={int(det is not None and det.valid)}/{int(det_used)} | ee=({ee_xyz[0]*1000:5.1f},{ee_xyz[1]*1000:+5.1f},{ee_xyz[2]*1000:4.1f})mm | "
                    f"jaw={latest_q[5]:.2f}->{q_cmd[5]:.2f}{' HOLD' if hold_state['on'] else ''} | roll={q_cmd[4]:+.2f} | {loop_ms:4.1f}ms",
                    flush=True,
                )
            _log("policy", bgr, det, det_used, q_cmd, loop_ms)
            step_idx += 1
            # 시뮬 성공 판정과 같은 흐름: 집기(턱 닫힘) -> 목표 안에서 턱 열림이 SUCCESS_HOLD_S 동안 유지
            hold_steps = hold_steps + 1 if latest_q[5] < JAW_HOLD_RAD else 0
            was_holding = was_holding or hold_steps >= int(0.5 * ctrl.hz)
            # 가장자리 보정으로 장면을 돌렸으면 목표 상자 축도 같이 돌아가 있으므로 되돌려서 판정한다
            d_goal = _rot2(-edge_vr) @ (last_valid_xy - ctrl.goal_center[:2])
            in_goal = bool(np.all(np.abs(d_goal) <= ctrl.goal_half_width - success_shrink))
            release_steps = release_steps + 1 if (was_holding and in_goal and latest_q[5] >= RELEASE_MIN_JAW_RAD) else 0
            stop_ok = release_steps >= int(SUCCESS_HOLD_S * ctrl.hz)
            if stop_ok and int(getattr(args, "stop_mode", STOP_MODE_DEFAULT)) == 2:
                fast = bool(np.all(np.abs(d_goal) <= ctrl.goal_half_width - STOP_FAST_M))
                ee_z_now = float(ctrl.kin.fk(latest_q[:5])[0][2])
                stop_ok = fast or ee_z_now > STOP_RET_Z_M or release_steps >= int(STOP_LONG_S * ctrl.hz)
            if not args.no_success_stop and stop_ok:
                print(f"[SUCCESS] 큐브가 목표 안 ({last_valid_xy[0]*1000:.1f}, {last_valid_xy[1]*1000:+.1f}) mm에 놓였습니다 "
                      f"(정책 {time.monotonic() - t_policy:.1f}s, 시작부터 {time.monotonic() - t_start:.1f}s; 규정은 시작 신호부터 30초 안에 놓고 2초 유지). 정책을 멈춥니다.")
                break
            rem = dt - (time.monotonic() - t_loop)
            if rem > 0:
                time.sleep(rem)

        # 4) 접힌 자세로 복귀 (Ctrl+C로 멈춘 경우에는 움직이지 않음)
        if not dry_run and not stop_flag and not args.no_return_home:
            q_now = latest_q.copy()
            if edge_vr > 0.0:  # 정책 좌표 회전을 되돌려 펴기와 같은 실제 경로로 돌아간다
                ctrl.set_board_alignment(alpha_base)
                q_now[0] += edge_vr
            ee_xyz, ee_app, _, _ = ctrl.kin.fk(q_now[:5])
            pitch = float(np.arcsin(np.clip(-ee_app[2], -1.0, 1.0)))
            up = ee_xyz.copy()
            up[2] = max(float(ee_xyz[2]), 0.12)
            q_up5, _ = ctrl.kin.solve_ik(up, pitch, q_now[:5], max_iters=60)
            q_up = np.r_[np.clip(q_up5, ctrl.q_low[:5], ctrl.q_high[:5]), GRIP_HIGH_RAD]
            back = plan_joint_path(q_now, q_up, ctrl.hz) + plan_joint_path(q_up, ready_q, ctrl.hz)
            home_path, home_kind, _ = plan_unfold(q_home, ready_q, ctrl.kin, ctrl.hz)
            back += [ready_q.copy()] + list(reversed(home_path[:-1])) + [q_home.copy()]
            print(f"[RETURN] 집게를 들어 올린 뒤 접힌 시작 자세로 돌아갑니다 ({len(back)*dt:.1f}s, 중단: Ctrl+C) ...")
            _run_path(back, "return")
    finally:
        yt_stop.set()
        cam.release()
        if vid_writer is not None:
            vid_writer.release()
        if csv_file is not None:
            csv_file.close()
        if args.show:
            cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()
        print("\n[DONE] Stopped cleanly.")
        if not args.no_record:
            print(f"  Saved telemetry CSV : {csv_path}")
            print(f"  Saved live video MP4: {mp4_path}")


def main() -> None:
    p = argparse.ArgumentParser(description="Lab 410 Jetson V4 48D RL Policy Runner")
    p.add_argument("--bundle", type=Path, default=KIT)
    p.add_argument("--self-test", action="store_true", help="Offline zero-hardware 48D NumPy inference & safety clamp test")
    p.add_argument("--dry-run", action="store_true", help="Torque-OFF live camera + ROS2 + RL test (publishes NOTHING)")
    p.add_argument("--mode", choices=("self_test", "ros2"), default="self_test")
    p.add_argument("--detector", choices=("opencv", "yolo", "hybrid"), default="opencv")
    p.add_argument("--homography", type=Path, default=KIT / "homography.json")
    p.add_argument("--hsv-config", type=Path, default=KIT / "config/hsv_default.yaml")
    p.add_argument("--yolo-model", type=Path, default=KIT / "models/vision_pose_best.pt")
    p.add_argument("--yolo-class", type=int, default=0, help="0=cube1, 1=cube2")
    p.add_argument("--yolo-conf", type=float, default=0.35)
    p.add_argument("--no-grip-cap", action="store_true",
                   help="Do not limit gripper squeeze while holding (policy gripper command passed through unchanged)")
    p.add_argument("--yolo-check", action="store_true",
                   help="(v9부터 기본 동작이라 효과 없음, 예전 명령 호환용) 처음 큐브 탐지는 항상 YOLO로 한다")
    p.add_argument("--yolo-track", action="store_true",
                   help="(v11부터 기본 동작이라 효과 없음, 예전 명령 호환용) 정책 동안에도 YOLO 큐브 박스 안에서만 HSV로 위치를 갱신한다")
    p.add_argument("--yolo-track-sync-every", type=int, default=0,
                   help="점검용: 0보다 크면 YOLO 추적을 스레드 대신 N장마다 제어 루프 안에서 돌린다")
    p.add_argument("--no-yolo", action="store_true",
                   help="점검용: YOLO 없이 HSV만으로 처음 큐브를 찾는다 (과제 공지상 시험에서는 사용 금지)")
    p.add_argument("--camera", default="csi", help="'csi' (Lab 410 default), '0' (USB), or '/top_cam' (ROS2)")
    p.add_argument("--flip-method", type=int, default=2, help="CSI nvvidconv flip-method (Lab 410 top camera needs 2 = 180 deg)")
    p.add_argument("--duration", type=float, default=30.0)
    p.add_argument("--auto-start", action="store_true", help="Skip the Enter confirmation (folded start -> observe cube -> unfold -> RL)")
    p.add_argument("--no-success-stop", action="store_true", help="Keep running the policy for the full --duration even after a detected success")
    p.add_argument("--success-shrink-mm", type=float, default=SUCCESS_SHRINK_M * 1000.0,
                   help="성공 정지 판정용 목표 상자를 이만큼 줄인다 mm (밑면 전체가 목표 안인지 보수적으로 판정)")
    p.add_argument("--area-gate", type=float, default=AREA_GATE_RATIO,
                   help="쥐기 전 카메라 위치 갱신에 필요한 검출 면적 비율 (기준 면적 대비, 12-18 이전 키트는 0.6)")
    p.add_argument("--cube-offset-mm", type=float, nargs=2, default=[0.0, 0.0], metavar=("DX", "DY"),
                   help="쥐기 전 카메라 큐브 위치를 정책에 이만큼 옮겨 보여 줌 (정책 좌표 mm, 실험용; 12-19 먼 오른쪽 45도 큐브는 턱 중심이 큐브보다 x +8~10 mm에서 닫힘)")
    p.add_argument("--sweep-z-mm", type=float, default=SWEEP_Z_M * 1000.0,
                   help="열린 집게가 큐브 옆으로 어긋나 있으면 이 높이(mm) 위에서 맞춘 뒤 내려가게 함 (0이면 끔, 12-19 오후 이전과 같음)")
    p.add_argument("--carry-z-min-mm", type=float, default=CARRY_Z_MIN_M * 1000.0,
                   help="쥔 큐브를 옮길 때 집게 명령 최저 높이 mm (먼저 들어 올리기 포함, 0이면 12-19 오전과 같음)")
    p.add_argument("--carry-release-r-mm", type=float, default=CARRY_RELEASE_R_M * 1000.0,
                   help="쥔 큐브가 목표 중심에서 이 거리 안이면 운반 높이 제한을 풀어 내려놓게 한다 mm")
    p.add_argument("--slip-restore-s", type=float, default=SLIP_RESTORE_S,
                   help="쥔 뒤 이 시간 안에 빈 집게가 되면 쥐기 전 카메라 위치로 되돌림 (0이면 끔)")
    p.add_argument("--loop-dt", choices=("real", "hybrid", "fixed"), default=LOOP_DT_MODE_DEFAULT,
                   help="Joint speed limit period in the policy loop: real = measured loop period (50-75 ms), hybrid = real except within 50 mm of the goal, fixed = 1/hz (previous runner)")
    p.add_argument("--stop-mode", type=int, default=STOP_MODE_DEFAULT, choices=(1, 2),
                   help="성공 정지 판정: 1 = 중심이 목표 안 + 턱 1초 열림, 2 = 중심이 목표 중앙 16 mm 밖이면 정책이 물러나거나 3초 열릴 때까지 이어 감")
    p.add_argument("--no-return-home", action="store_true", help="Stay where the policy ended instead of returning to the folded start pose")
    p.add_argument("--show", action="store_true", help="Show live OpenCV window during run")
    p.add_argument("--no-record", action="store_true", help="Disable automatic MP4 & CSV logging in logs/")
    p.add_argument("--no-board-align", action="store_true", help="Disable the board-yaw virtual shoulder_pan alignment")
    p.add_argument("--sag-comp", dest="sag_comp", action="store_true", default=SAG_COMP,
                   help="Pre-compensate real servo gravity sag on policy joint commands")
    p.add_argument("--no-sag-comp", dest="sag_comp", action="store_false", help="Disable gravity sag compensation")
    p.add_argument("--js-queue-depth", type=int, default=JS_QUEUE_DEPTH,
                   help="Queue depth of the /real/joint_states subscription (1 = always the newest joint state; 10 = v11 behaviour)")
    p.add_argument("--stall-explore-s", type=float, default=STALL_EXPLORE_S,
                   help="Seconds of SAC-distribution sampling after the policy stalls with an open gripper (0 = always deterministic)")
    p.add_argument("--ee-z-max-mm", type=float, default=EE_CMD_Z_MAX_M * 1000.0,
                   help="정책 EE 명령 높이 상한 mm (0이면 끔; 기본 90)")
    p.add_argument("--aim-offset-mm", type=float, nargs=2, default=list(AIM_OFFSET_MM), metavar=("DX", "DY"),
                   help="정책에 보여 줄 목표를 이만큼 옮긴다 (정책 좌표 mm, 놓는 위치 편향 보정; 0 0이면 끔)")
    p.add_argument("--edge-rot-max-deg", type=float, default=float(np.degrees(EDGE_ROT_MAX_RAD)),
                   help="오른쪽(-y) 가장자리 큐브 가상 회전 최대 각도 deg (0이면 끔; 기본 2.58)")
    p.add_argument("--edge-rot-far-max-deg", type=float, default=float(np.degrees(EDGE_ROT_FAR_MAX_RAD)),
                   help="Edge rotation limit for far cubes (policy x >= 315 mm); 0 or <= --edge-rot-max-deg keeps the previous behaviour")
    p.add_argument("--edge-rot-target-y-mm", type=float, default=EDGE_ROT_TARGET_Y_M * 1000.0,
                   help="가장자리 보정 후 정책에 보일 큐브 y mm (기본 -40)")
    args = p.parse_args()

    ctrl = PolicyController(args.bundle)
    if args.self_test or (args.mode == "self_test" and not args.dry_run):
        q = np.array(ctrl.ctrl["ready_rad"], dtype=np.float64)
        qd = np.zeros(6, dtype=np.float64)
        cube_xy = np.array([0.30, 0.00], dtype=np.float64)
        t0 = time.perf_counter()
        for _ in range(100):
            q_cmd, act = ctrl.step(q, qd, cube_xy)
        dt_ms = (time.perf_counter() - t0) * 10.0
        assert np.all(q_cmd >= ctrl.q_low - 1e-9) and np.all(q_cmd <= ctrl.q_high + 1e-9), "Joint clamp violated!"
        print(
            f"Jetson offline self-test OK | mode={ctrl.action_mode} | obs_dim={ctrl.manifest['obs_dim']} | "
            f"avg step={dt_ms:.3f} ms | sample q_cmd={np.round(q_cmd, 4)}"
        )
        return
    run_ros2_live(args, ctrl, dry_run=bool(args.dry_run))


if __name__ == "__main__":
    main()
