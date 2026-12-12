#!/usr/bin/env python3
"""Step 1: One-click Lab 410 Jetson Environment Doctor.

Verifies ROS 2, system GStreamer OpenCV, NumPy, PyYAML, Feetech STS3215 SDK, /dev/ttyACM0 permissions,
V4 48D pure-NumPy actor weights & inference latency, and the YOLO/CUDA environment (required in v9).
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

KIT = Path(__file__).resolve().parent


def check(label: str, ok: bool, detail: str, fix: str = "", warn_only: bool = False) -> bool:
    tag = "[PASS]" if ok else ("[WARN]" if warn_only else "[FAIL]")
    print(f"{tag} {label}: {detail}")
    if (not ok) and fix:
        print(f"       -> 해결법: {fix}")
    return ok or warn_only


def main() -> int:
    print("=" * 72)
    print("  Lab 410 Jetson V4 실행 환경 종합 진단 (check_jetson_env.py)")
    print("=" * 72)
    print(f"Python: {sys.executable} ({sys.version.split()[0]})")
    print(f"Kit dir: {KIT}\n")

    all_ok = True

    # 1. Core Python libraries (required for ALL modes)
    try:
        import numpy as np
        all_ok &= check("NumPy", True, f"version {np.__version__}")
    except Exception as e:
        all_ok &= check("NumPy", False, str(e), "시스템 Python 또는 --system-site-packages venv를 사용하세요.")
        return 1

    try:
        import yaml
        all_ok &= check("PyYAML", True, f"version {getattr(yaml, '__version__', 'installed')}")
    except Exception as e:
        all_ok &= check("PyYAML", False, str(e), "python3 -m pip install 'PyYAML>=5.4,<7'")

    try:
        import cv2
        binfo = cv2.getBuildInformation()
        has_gst = "GStreamer:                   YES" in binfo or ("GStreamer:" in binfo and "YES" in binfo.split("GStreamer:")[1].splitlines()[0])
        all_ok &= check("OpenCV", True, f"version {cv2.__version__} (GStreamer={'YES' if has_gst else 'NO'})")
        if not has_gst:
            check(
                "OpenCV GStreamer (CSI 카메라용)",
                False,
                "현재 OpenCV에 GStreamer 지원이 없습니다 (pip opencv-python이 시스템 OpenCV를 덮어썼을 수 있음).",
                "CSI 카메라 사용 시 시스템 OpenCV를 유지하세요 (USB 카메라는 --camera 0 사용 가능).",
                warn_only=True,
            )
    except Exception as e:
        all_ok &= check("OpenCV", False, str(e), "Jetson 시스템 OpenCV를 사용하는 --system-site-packages 환경을 확인하세요.")

    # 2. ROS 2 Python bindings
    try:
        import rclpy  # noqa: F401
        from sensor_msgs.msg import JointState  # noqa: F401
        from std_srvs.srv import SetBool  # noqa: F401
        all_ok &= check("ROS 2 (rclpy / sensor_msgs / std_srvs)", True, "import OK")
    except Exception as e:
        all_ok &= check(
            "ROS 2 (rclpy)",
            False,
            str(e),
            "source ~/ros2_base/install/setup.bash 실행 후 다시 시도하세요.",
        )

    # 3. Feetech servo SDK & serial port
    try:
        import vassar_feetech_servo_sdk  # noqa: F401
        all_ok &= check("Feetech STS3215 SDK", True, "vassar_feetech_servo_sdk import OK")
    except Exception as e:
        check(
            "Feetech STS3215 SDK",
            False,
            str(e),
            "Jetson 시스템 Python으로 실행하거나 'pip install vassar-feetech-servo-sdk' 설치 (arm_io_node.py 실행 시 필요)",
            warn_only=True,
        )

    dev = Path("/dev/ttyACM0")
    if dev.exists():
        rw = os.access(dev, os.R_OK | os.W_OK)
        check("시리얼 포트 /dev/ttyACM0", rw, "존재 & 읽기/쓰기 권한 OK" if rw else "권한 없음", "sudo chmod 666 /dev/ttyACM0 또는 dialout 그룹 확인", warn_only=True)
    else:
        check("시리얼 포트 /dev/ttyACM0", False, "장치 미연결 (오프라인 테스트 중이면 정상)", "로봇팔 USB 케이블 연결 후 ls -l /dev/ttyACM0 확인", warn_only=True)

    # 4. V4 48D Pure-NumPy Actor Weights & Kinematics Self-Test
    try:
        wpath = KIT / "models/actor_weights.npz"
        d = np.load(wpath, allow_pickle=False)
        w0_shape = d["W0"].shape
        assert w0_shape == (256, 48), f"Unexpected W0 shape {w0_shape}"

        from jetson_runner import PolicyController
        ctrl = PolicyController(KIT)
        q = np.array(ctrl.ctrl["ready_rad"], dtype=np.float64)
        qd = np.zeros(6, dtype=np.float64)
        cube_xy = np.array([0.30, 0.00], dtype=np.float64)
        t0 = time.perf_counter()
        for _ in range(100):
            q_cmd, _ = ctrl.step(q, qd, cube_xy)
        ms = (time.perf_counter() - t0) * 10.0
        in_bounds = bool(np.all(q_cmd >= ctrl.q_low - 1e-9) and np.all(q_cmd <= ctrl.q_high + 1e-9))
        all_ok &= check(
            "V4 48D 정책 추론 & 3중 관절 클램프",
            in_bounds,
            f"obs_dim=48, avg={ms:.3f} ms/step, wrist_roll={q_cmd[4]:.3f} rad in [{ctrl.q_low[4]}, {ctrl.q_high[4]}]",
        )
    except Exception as e:
        all_ok &= check("V4 48D 정책 추론", False, str(e))

    # 5. YOLO environment (v9: the first cube detection always uses YOLO, required by the course notice)
    print("\n--- [필수] YOLO 환경 점검 (v9 실행기는 처음 큐브 탐지를 YOLO로 하므로 ~/week7/.venv가 필요) ---")
    try:
        import torch
        cuda_ok = torch.cuda.is_available()
        check("PyTorch / CUDA", cuda_ok, f"torch {torch.__version__}, CUDA={'ON' if cuda_ok else 'OFF'}",
              "CUDA가 꺼져 있으면 YOLO가 느립니다. Jetson NVIDIA torch 환경(~/week7/.venv)을 활성화하세요", warn_only=True)
    except Exception as e:
        all_ok &= check("PyTorch", False, f"미설치 ({e})", "source ~/week7/.venv/bin/activate")

    try:
        import ultralytics
        pt_ok = (KIT / "models/vision_pose_best.pt").is_file()
        all_ok &= check("Ultralytics YOLO", pt_ok, f"ultralytics {ultralytics.__version__}, vision_pose_best.pt={'OK' if pt_ok else 'MISSING'}",
                        "models/vision_pose_best.pt가 있는지 확인하세요")
    except Exception as e:
        all_ok &= check("Ultralytics YOLO", False, f"미설치 ({e})", "source ~/week7/.venv/bin/activate")

    print("\n" + "=" * 72)
    if all_ok:
        print("  진단 완료: 필수 항목 모두 통과! JETSON_GUIDE.md의 Step 2로 진행하세요.")
        return 0
    print("  진단 경고: [FAIL] 항목을 위의 해결법대로 조치한 뒤 다시 실행하세요.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
