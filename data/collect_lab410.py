#!/usr/bin/env python3
"""Lab 410 SO-101 단일 파일 올인원 실측 수집기 (CSI 1회 오픈 · 6축 안전 한계 실측 · 단일 ZIP 출력).

터미널 1에서 arm_io_node.py가 켜진 상태(토크 OFF!)로 터미널 2에서 실행하세요:
  source ~/ros2_base/install/setup.bash
  python3 ~/collect_lab410.py

수집 항목 (원하는 단계는 s로 건너뛰기, 잘못 찍으면 r로 즉시 삭제·재측정, 추가는 a):
  1/7 카메라 방향 확인 (F=180도 소프트웨어 전환, CSI 재열기 없음)
  2/7 빈 작업판 1080p 원본 3장 + 60mm 체커보드 5점 보정
  3/7 파란 큐브 1클릭 자동 HSV 추출 (슬라이더 조절 불필요)
  4/7 정지 파란 큐브 10컷 (위치·45°·높이 0/25mm·측면조명/그림자) + 가림 2회(중앙/목표)
  5/7 토크 OFF 6축 관절별 안전 최소/최대 한계 하나씩 실측 + 핵심 기준 자세 5종 (준비·수평·큐브파지·도달)
  6/7 토크 OFF 6점 큐브-터치 핸드아이 보정 (일직선 회피) + 선택 10초 손 시연 녹화
  7/7 (선택 · 기본 건너뜀) 실측 안전 한계 내 ±0.05 rad(약 3°) 미세 서보 지연·유격 & 안전 파지 계측
  마무리: 종료 빈 작업판 1장 -> ~/lab410_collected_data.zip 자동 생성
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import platform
import select
import sys
import threading
import time
import zipfile

import cv2
import numpy as np
import yaml


# ---------------------------------------------------------------------------
# Official robot.xml pure-NumPy FK (0.00 um match vs MuJoCo)
# ---------------------------------------------------------------------------
JOINT_NAMES = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")

JOINT_LIMIT_PROMPTS = (
    ("shoulder_pan",  "베이스 좌/우 회전(1축)", "안전한 오른쪽 끝", "안전한 왼쪽 끝"),
    ("shoulder_lift", "어깨 앞/뒤(2축)",       "안전한 뒤쪽(접힘) 끝", "안전한 앞쪽(숙임) 끝"),
    ("elbow_flex",    "팔꿈치 굽힘/폄(3축)",   "안전한 폄(위) 끝", "안전한 굽힘(아래) 끝"),
    ("wrist_flex",    "손목 상/하 꺾임(4축)",  "안전한 위쪽 꺾임 끝", "안전한 아래쪽 꺾임 끝"),
    ("wrist_roll",    "손목 회전(5축·선 주의!)", "카메라 선 안전한 오른쪽 끝", "카메라 선 안전한 왼쪽 끝"),
    ("gripper",       "그리퍼 개폐(6축)",       "완전히 닫힌 끝", "완전히 최대로 열린 끝"),
)

CHAIN_OFFSETS = np.array([
    [ 0.0388353, -8.97657e-09,  0.0624],
    [-0.0303992, -0.0182778,   -0.0542],
    [-0.11257,   -0.028,        1.73763e-16],
    [-0.1349,     0.0052,       3.62355e-17],
    [ 5.55112e-17, -0.0611,     0.0181],
], dtype=np.float64)

CHAIN_QUATS = np.array([
    [ 3.56167e-16,  1.22818e-15, -1.0,         -4.14635e-16],
    [ 0.5,         -0.5,         -0.5,         -0.5],
    [ 0.707107,    -5.98613e-17, -2.58051e-17,  0.707107],
    [ 0.707107,     9.58722e-16, -7.51313e-16, -0.707107],
    [ 0.0172091,   -0.0172091,    0.706897,     0.706897],
], dtype=np.float64)

PINCH_LOCAL = np.array([0.0045, 0.0, -0.094], dtype=np.float64)


def _quat_to_mat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z),       2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z),       1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y),       2.0 * (y * z + w * x),       1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)


CHAIN_FRAMES = np.array([_quat_to_mat(q) for q in CHAIN_QUATS], dtype=np.float64)


def fk_pinch(q5: np.ndarray) -> tuple[np.ndarray, float]:
    pos = np.zeros(3, dtype=np.float64)
    R = np.eye(3, dtype=np.float64)
    for i in range(5):
        pos = pos + R @ CHAIN_OFFSETS[i]
        R = R @ CHAIN_FRAMES[i]
        ci, si = float(np.cos(q5[i])), float(np.sin(q5[i]))
        R = R @ np.array([[ci, -si, 0.0], [si, ci, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    pinch = pos + R @ PINCH_LOCAL
    approach = -R[:, 2]
    pitch_deg = float(np.rad2deg(np.arcsin(np.clip(-approach[2], -1.0, 1.0))))
    return pinch, pitch_deg


# ---------------------------------------------------------------------------
# Safe Jetson GTK OpenCV helpers
# ---------------------------------------------------------------------------
def window_closed(win: str) -> bool:
    try:
        vis = cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE)
        return vis == 0 if vis >= 0 else False
    except cv2.error:
        return True


def draw_banner(img: np.ndarray, line1: str, line2: str = "") -> np.ndarray:
    view = img.copy()
    cv2.rectangle(view, (0, 0), (view.shape[1], 56 if line2 else 30), (20, 20, 20), -1)
    cv2.putText(view, line1, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (0, 255, 255), 2)
    if line2:
        cv2.putText(view, line2, (10, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (220, 255, 220), 1)
    return view


# ---------------------------------------------------------------------------
# Single-open CSI / USB / ROS2 Camera (NEVER reopens CSI during session!)
# ---------------------------------------------------------------------------
def build_csi_pipeline(sensor_id: int = 0) -> str:
    return (
        f"nvarguscamerasrc sensor-id={sensor_id} ! "
        "video/x-raw(memory:NVMM), width=1920, height=1080, framerate=30/1, format=NV12 ! "
        "nvvidconv flip-method=0 ! video/x-raw, format=BGRx ! "
        "videoconvert ! video/x-raw, format=BGR ! "
        "appsink max-buffers=1 drop=true sync=false"
    )


class PersistentCamera:
    def __init__(self, source: str = "csi", flip_180: bool = True, ros_node=None):
        self.source = str(source)
        self.flip_180 = bool(flip_180)
        self._cap = None
        self._ros_frame = None
        self._ros_lock = threading.Lock()

        if self.source.startswith("/"):
            if ros_node is None:
                raise RuntimeError(f"ROS 2 토픽({self.source}) 구독에는 rclpy가 필요합니다.")
            from cv_bridge import CvBridge
            from rclpy.qos import qos_profile_sensor_data
            from sensor_msgs.msg import Image

            bridge = CvBridge()

            def _on_img(msg):
                fr = bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
                with self._ros_lock:
                    self._ros_frame = fr

            ros_node.create_subscription(Image, self.source, _on_img, qos_profile_sensor_data)
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                with self._ros_lock:
                    if self._ros_frame is not None:
                        return
                time.sleep(0.05)
            raise RuntimeError(f"ROS 2 카메라 토픽({self.source})에서 5초간 프레임이 들어오지 않았습니다.")

        src_low = self.source.lower()
        if src_low == "csi" or src_low.startswith("csi:"):
            sid = int(src_low.split(":")[1]) if ":" in src_low else 0
            pipe = build_csi_pipeline(sid)
            self._cap = cv2.VideoCapture(pipe, cv2.CAP_GSTREAMER)
            if not self._cap.isOpened():
                self._cap.release()
                time.sleep(1.0)
                self._cap = cv2.VideoCapture(pipe, cv2.CAP_GSTREAMER)
        elif self.source.isdigit():
            self._cap = cv2.VideoCapture(int(self.source))
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
            self._cap.set(cv2.CAP_PROP_FPS, 30)
        else:
            self._cap = cv2.VideoCapture(self.source)

        if self._cap is None or not self._cap.isOpened():
            if self._cap is not None:
                self._cap.release()
            raise RuntimeError(
                f"카메라를 열 수 없습니다: '{self.source}'.\n"
                "  1) 다른 카메라 프로그램이 켜져 있으면 닫거나, --camera /top_cam 으로 실행하세요.\n"
                "  2) USB 웹캠이면 --camera 0 으로 실행하세요."
            )

        deadline = time.monotonic() + 6.0
        while time.monotonic() < deadline:
            ok, fr = self._cap.read()
            if ok and fr is not None:
                return
            time.sleep(0.05)
        self.release()
        raise RuntimeError("카메라는 열렸으나 6초 동안 첫 프레임이 들어오지 않았습니다.")

    def read(self) -> tuple[np.ndarray, np.ndarray]:
        if self.source.startswith("/"):
            with self._ros_lock:
                native = None if self._ros_frame is None else self._ros_frame.copy()
            if native is None:
                raise RuntimeError("ROS 카메라 프레임 없음")
        else:
            for _ in range(15):
                ok, native = self._cap.read()
                if ok and native is not None:
                    break
                time.sleep(0.02)
            else:
                raise RuntimeError("카메라 프레임 읽기 실패")
        if self.flip_180:
            native = cv2.rotate(native, cv2.ROTATE_180)
        small = (
            cv2.resize(native, (640, 480), interpolation=cv2.INTER_AREA)
            if native.shape[:2] != (480, 640)
            else native.copy()
        )
        return small, native

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None


# ---------------------------------------------------------------------------
# ROS 2 interface: read-only /real/joint_states + optional Stage 7 micro-probe
# ---------------------------------------------------------------------------
class ArmBridge:
    """Subscribes read-only to /real/joint_states; optionally publishes micro-probe targets ONLY in Stage 7."""

    def __init__(self):
        self.node = None
        self.available = False
        self._pub = None
        self._torque_cli = None
        self._lock = threading.Lock()
        self._latest_q = None
        self._latest_ts = 0.0
        self._stop = threading.Event()
        self._thread = None

    def start(self) -> bool:
        try:
            import rclpy
            from sensor_msgs.msg import JointState
            from std_srvs.srv import SetBool
        except Exception:
            return False

        try:
            if not rclpy.ok():
                rclpy.init()
            self.node = rclpy.create_node("lab410_collector")

            def _on_js(msg):
                idx = {n: i for i, n in enumerate(msg.name)}
                if all(n in idx for n in JOINT_NAMES):
                    q = np.array([float(msg.position[idx[n]]) for n in JOINT_NAMES], dtype=np.float64)
                    with self._lock:
                        self._latest_q = q
                        self._latest_ts = time.monotonic()

            self.node.create_subscription(JointState, "/real/joint_states", _on_js, 10)
            self._pub = self.node.create_publisher(JointState, "/joint_targets", 10)
            self._torque_cli = self.node.create_client(SetBool, "/robot/set_torque")
            self._thread = threading.Thread(target=self._spin, daemon=True)
            self._thread.start()
            deadline = time.monotonic() + 1.5
            while time.monotonic() < deadline:
                if self.get(max_age=1.0) is not None:
                    self.available = True
                    return True
                time.sleep(0.05)
            return False
        except Exception:
            return False

    def _spin(self) -> None:
        import rclpy
        while not self._stop.is_set() and rclpy.ok():
            try:
                rclpy.spin_once(self.node, timeout_sec=0.02)
            except Exception:
                time.sleep(0.05)

    def get(self, max_age: float = 0.5) -> np.ndarray | None:
        with self._lock:
            if self._latest_q is None or (time.monotonic() - self._latest_ts) > max_age:
                return None
            return self._latest_q.copy()

    def set_torque(self, enable: bool) -> bool:
        from std_srvs.srv import SetBool
        if self._torque_cli is None or not self._torque_cli.wait_for_service(timeout_sec=2.0):
            return False
        req = SetBool.Request()
        req.data = bool(enable)
        fut = self._torque_cli.call_async(req)
        deadline = time.monotonic() + 3.0
        while not fut.done() and time.monotonic() < deadline:
            time.sleep(0.02)
        return bool(fut.done() and fut.result() is not None and fut.result().success)

    def publish_target(self, q6: np.ndarray) -> None:
        from sensor_msgs.msg import JointState
        msg = JointState()
        msg.header.stamp = self.node.get_clock().now().to_msg()
        msg.name = list(JOINT_NAMES)
        msg.position = [float(v) for v in q6]
        self._pub.publish(msg)

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self.node is not None:
            try:
                self.node.destroy_node()
            except Exception:
                pass
            self.node = None
            try:
                import rclpy
                if rclpy.ok():
                    rclpy.shutdown()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Live terminal reader for interactive joint-limit measurement
# ---------------------------------------------------------------------------
def wait_enter_showing_joint(arm: ArmBridge, axis_idx: int, prompt: str) -> np.ndarray | None:
    """Display live joint value at ~8 Hz while operator moves arm by hand until Enter (or 's' to skip)."""
    name = JOINT_NAMES[axis_idx]
    print(f"  -> {prompt}", flush=True)
    while True:
        q = arm.get(max_age=1.0)
        if q is not None:
            v = q[axis_idx]
            print(f"\r     [실시간] {name} = {v:+.4f} rad ({np.rad2deg(v):+6.1f}°)   [Enter=기록 / s=건너뛰기] ", end="", flush=True)
        else:
            print("\r     [대기] /real/joint_states 수신 중...   ", end="", flush=True)
        rlist, _, _ = select.select([sys.stdin], [], [], 0.12)
        if rlist:
            line = sys.stdin.readline().strip().lower()
            print("", flush=True)
            if line == "s":
                return None
            samples = []
            for _ in range(8):
                qs = arm.get(max_age=1.0)
                if qs is not None:
                    samples.append(qs)
                time.sleep(0.03)
            if samples:
                return np.median(samples, axis=0)
            print("  [경고] 관절값 미수신 — 터미널 1(arm_io_node.py)을 확인하세요.")


def build_safe_bounds(measured_limits: dict) -> tuple[np.ndarray, np.ndarray]:
    """Build strictly-safe working [low, high] arrays from operator-measured limits (with 5% inward margin)."""
    # Conservative fallback if an axis was skipped
    low = np.array([-1.5, -1.3, -1.3, -1.3, 0.25, 0.0], dtype=np.float64)
    high = np.array([ 1.5,  1.3,  1.3,  1.3, 2.65, 2.1], dtype=np.float64)
    for idx, name in enumerate(JOINT_NAMES):
        entry = measured_limits.get(name)
        if entry and "min_rad" in entry and "max_rad" in entry:
            lo = float(entry["min_rad"])
            hi = float(entry["max_rad"])
            if hi - lo > 0.05:
                margin = min(0.04, 0.05 * (hi - lo))
                low[idx] = lo + margin
                high[idx] = hi - margin
    return low, high


# ---------------------------------------------------------------------------
# Detection & Homography helpers
# ---------------------------------------------------------------------------
DEFAULT_HSV_LOW = (95, 155, 50)
DEFAULT_HSV_HIGH = (120, 255, 220)
DEFAULT_MIN_AREA = 60.0
DEFAULT_MAX_AREA = 2500.0


def build_mask(bgr: np.ndarray, lo: tuple[int, int, int], hi: tuple[int, int, int]) -> np.ndarray:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    if lo[0] <= hi[0]:
        m = cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
    else:
        m1 = cv2.inRange(hsv, np.array((0, lo[1], lo[2]), np.uint8), np.array(hi, np.uint8))
        m2 = cv2.inRange(hsv, np.array(lo, np.uint8), np.array((179, hi[1], hi[2]), np.uint8))
        m = cv2.bitwise_or(m1, m2)
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def detect_cube(bgr: np.ndarray, lo, hi, H: np.ndarray | None = None,
                min_area: float = DEFAULT_MIN_AREA, max_area: float = DEFAULT_MAX_AREA) -> dict:
    mask = build_mask(bgr, lo, hi)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    best_area = 0.0
    for c in contours:
        area = float(cv2.contourArea(c))
        if min_area <= area <= max_area and area > best_area:
            best = c
            best_area = area
    if best is None:
        return {"valid": False, "uv": None, "xy_m": None, "area_px": 0.0, "mask": mask}
    M = cv2.moments(best)
    if M["m00"] <= 1e-6:
        return {"valid": False, "uv": None, "xy_m": None, "area_px": 0.0, "mask": mask}
    u, v = float(M["m10"] / M["m00"]), float(M["m01"] / M["m00"])
    xy = None
    if H is not None:
        p = H @ np.array([u, v, 1.0], dtype=np.float64)
        if abs(p[2]) > 1e-9:
            xy = (p[:2] / p[2]).tolist()
    return {"valid": True, "uv": [round(u, 2), round(v, 2)], "xy_m": xy, "area_px": round(best_area, 1), "mask": mask}


def auto_hsv_from_clicks(bgr: np.ndarray, clicks: list[tuple[int, int]], patch_r: int = 4) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h_img, w_img = hsv.shape[:2]
    cube_samples = []
    for cx, cy in clicks:
        x0, x1 = max(0, cx - patch_r), min(w_img, cx + patch_r + 1)
        y0, y1 = max(0, cy - patch_r), min(h_img, cy + patch_r + 1)
        cube_samples.append(hsv[y0:y1, x0:x1].reshape(-1, 3))
    pts = np.vstack(cube_samples).astype(np.float64)
    p_lo = np.percentile(pts, 5, axis=0)
    p_hi = np.percentile(pts, 95, axis=0)
    h_lo = int(np.clip(np.floor(p_lo[0] - 12), 0, 179))
    h_hi = int(np.clip(np.ceil(p_hi[0] + 12), 0, 179))
    s_lo = int(np.clip(np.floor(p_lo[1] - 75), 80, 180))
    s_hi = 255
    v_lo = int(np.clip(np.floor(p_lo[2] - 110), 30, 100))
    v_hi = int(np.clip(np.ceil(p_hi[2] + 35), 180, 235))
    bg_mask = np.ones((h_img, w_img), dtype=bool)
    for cx, cy in clicks:
        bg_mask[max(0, cy - 25):min(h_img, cy + 26), max(0, cx - 25):min(w_img, cx + 26)] = False
    same_h = bg_mask & (hsv[:, :, 0] >= h_lo) & (hsv[:, :, 0] <= h_hi) & (hsv[:, :, 2] >= v_lo) & (hsv[:, :, 2] <= v_hi)
    if np.any(same_h):
        bg_s_99 = float(np.percentile(hsv[same_h, 1], 99))
        if bg_s_99 + 15.0 < p_lo[1]:
            s_lo = max(s_lo, min(int(round(bg_s_99 + 18.0)), int(round(p_lo[1] - 25.0))))
    return (h_lo, s_lo, v_lo), (h_hi, s_hi, v_hi)


def fit_homography(pixels, world_xy, max_err_mm: float = 8.0) -> tuple[np.ndarray, list[float]]:
    src = np.asarray(pixels, dtype=np.float64)
    dst = np.asarray(world_xy, dtype=np.float64)
    if len(src) < 4 or np.linalg.matrix_rank(src - src.mean(0)) < 2 or np.linalg.matrix_rank(dst - dst.mean(0)) < 2:
        raise ValueError("보정점이 한 직선에 있거나 수가 부족합니다.")
    H, _ = cv2.findHomography(src, dst, method=0)
    if H is None or not np.all(np.isfinite(H)) or np.linalg.matrix_rank(H) != 3:
        raise ValueError("호모그래피 계산 실패 — 점 위치와 순서를 확인하세요.")
    mapped = cv2.perspectiveTransform(src.reshape(-1, 1, 2), H).reshape(-1, 2)
    errs = (np.linalg.norm(mapped - dst, axis=1) * 1000.0).tolist()
    if max(errs) > max_err_mm:
        raise ValueError(f"최대 잔차 {max(errs):.2f} mm > {max_err_mm:.1f} mm — 점 순서/위치를 확인하고 다시 찍으세요.")
    return H, [round(float(e), 3) for e in errs]


def draw_guides(frame: np.ndarray, H: np.ndarray | None, target_xy=None, target_tag: str = "") -> np.ndarray:
    view = frame.copy()
    if H is None:
        return view
    try:
        H_inv = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return view

    def to_px(x, y):
        p = H_inv @ np.array([x, y, 1.0], dtype=np.float64)
        if abs(p[2]) < 1e-9:
            return None
        return (int(round(p[0] / p[2])), int(round(p[1] / p[2])))

    for poly, col, th in (
        ([(0.27, 0.06), (0.33, 0.06), (0.33, -0.06), (0.27, -0.06)], (255, 220, 0), 1),
        ([(0.365, 0.025), (0.415, 0.025), (0.415, -0.025), (0.365, -0.025)], (0, 200, 255), 2),
    ):
        pts = [to_px(x, y) for x, y in poly]
        if all(p is not None for p in pts):
            cv2.polylines(view, [np.array(pts, np.int32).reshape(-1, 1, 2)], True, col, th)
    rp = to_px(0.27, 0.0)
    if rp:
        cv2.circle(view, rp, 5, (0, 0, 255), -1)
    if target_xy is not None:
        tp = to_px(target_xy[0], target_xy[1])
        if tp:
            cv2.circle(view, tp, 18, (0, 255, 0), 3)
            cv2.drawMarker(view, tp, (0, 255, 0), cv2.MARKER_CROSS, 22, 2)
            if target_tag:
                cv2.putText(view, target_tag, (tp[0] + 20, max(70, tp[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    return view


def save_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def save_png(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), img) or not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"이미지 저장 실패: {path}")


def click_one_point(frame: np.ndarray, title: str, detail: str = "Click point -> C/SPACE | R: redo | ESC: cancel") -> list[int]:
    win = "Lab410 Collector - Click"
    pt: list[int] = []

    def _mouse(ev, x, y, flags, param):
        if ev == cv2.EVENT_LBUTTONDOWN:
            pt[:] = [int(x), int(y)]

    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 960, 720)
    cv2.setMouseCallback(win, _mouse)
    try:
        while True:
            view = draw_banner(frame, title, detail)
            if pt:
                cv2.circle(view, tuple(pt), 7, (0, 0, 255), 2)
                cv2.drawMarker(view, tuple(pt), (0, 255, 255), cv2.MARKER_CROSS, 18, 2)
            cv2.imshow(win, view)
            k = cv2.waitKey(30) & 0xFF
            if k == 27 or window_closed(win):
                raise KeyboardInterrupt
            if k in (ord("r"), ord("R")):
                pt.clear()
            if k in (ord("c"), ord("C"), 32, 13) and pt:
                return pt.copy()
    finally:
        cv2.destroyWindow(win)


def pack_session(session: Path, target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".partial")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as zf:
        for p in sorted(session.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(session)
            if any(part.startswith("_") for part in rel.parts):
                continue
            comp = zipfile.ZIP_STORED if p.suffix.lower() in (".png", ".jpg", ".avi", ".mp4") else zipfile.ZIP_DEFLATED
            zf.write(p, f"{session.name}/{rel.as_posix()}", compress_type=comp)
    with zipfile.ZipFile(tmp) as zf:
        bad = zf.testzip()
        if bad:
            raise RuntimeError(f"ZIP CRC 손상: {bad}")
    tmp.replace(target)
    return target


# ---------------------------------------------------------------------------
# Stage definitions
# ---------------------------------------------------------------------------
BOARD_RECT_5PT = (
    ("1/5 빨간 원형 기준점 (270, 0)", 0.270, 0.000),
    ("2/5 빨간 점에서 왼쪽(+Y) 2칸 꼭짓점 (270, +120)", 0.270, 0.120),
    ("3/5 빨간 점에서 오른쪽(-Y) 2칸 꼭짓점 (270, -120)", 0.270, -0.120),
    ("4/5 빨간 점에서 위로(+X) 2칸·오른쪽(-Y) 2칸 (390, -120)", 0.390, -0.120),
    ("5/5 빨간 점에서 위로(+X) 2칸·왼쪽(+Y) 2칸 (390, +120)", 0.390, 0.120),
)

STATIC_SHOTS = (
    ("center_0deg", (0.300, 0.000), False, "파란 큐브를 중앙(빨간 점에서 위로 반 칸, 초록 원)에 0°로 놓고 손 빼기"),
    ("center_45deg", (0.300, 0.000), False, "같은 중앙 자리에서 파란 큐브를 45°(마름모)로 돌려 놓고 손 빼기"),
    ("start_near", (0.270, 0.000), False, "빨간 점 바로 위(가장 가까운 시작 경계)에 0°로 놓고 손 빼기"),
    ("start_far", (0.330, 0.000), False, "빨간 점에서 위로 1칸 꼭짓점(먼 시작 경계)에 0°로 놓고 손 빼기"),
    ("start_left", (0.300, 0.060), False, "중앙에서 왼쪽(+Y) 1칸에 0°로 놓고 손 빼기"),
    ("start_right", (0.300, -0.060), False, "중앙에서 오른쪽(-Y) 1칸에 0°로 놓고 손 빼기"),
    ("goal_center", (0.390, 0.000), False, "목표 중심(빨간 점에서 위로 2칸 꼭짓점)에 0°로 놓고 손 빼기"),
    ("height_0mm_red", (0.270, 0.000), False, "[높이 0mm] 빨간 점 정중앙에 파란 큐브 1개만 0°로 놓고 손 빼기"),
    ("height_25mm_red", (0.270, 0.000), False, "[높이 +25mm] 빨간 점 위에 다른 색 큐브 1개 깔고 그 위에 파란 큐브 2단 쌓기 (없으면 S)"),
    ("side_light_or_shadow", (0.300, 0.000), False, "[조명·그림자 강인성] 중앙 큐브에 옆에서 폰 라이트/손 그림자를 비춘 상태로 촬영 (없으면 S)"),
    ("occlusion_center_6s", (0.300, 0.000), True, "[가림 1/2 · 중앙 6초] 2초 보임 -> 2초 손으로 완전 가림 -> 2초 복귀"),
    ("occlusion_goal_6s", (0.390, 0.000), True, "[가림 2/2 · 목표 6초] 목표 중앙 큐브: 2초 보임 -> 2초 완전 가림 -> 2초 복귀"),
)

TOUCH_6PT = (
    ("1/6 빨간 기준점 (270, 0)", "P1_red", (0.270, 0.000)),
    ("2/6 빨간 점에서 왼쪽 1칸 (270, +60)", "P2_left", (0.270, 0.060)),
    ("3/6 빨간 점에서 오른쪽 1칸 (270, -60)", "P3_right", (0.270, -0.060)),
    ("4/6 빨간 점에서 위로 1칸·왼쪽 1칸 (330, +60)", "P4_up_left", (0.330, 0.060)),
    ("5/6 목표 중심 (빨간 점에서 위로 2칸, 390, 0)", "P5_goal", (0.390, 0.000)),
    ("6/6 독립 검증점 (빨간 점에서 위로 1칸·오른쪽 반 칸, 330, -30)", "P6_holdout", (0.330, -0.030)),
)

REF_POSES = (
    ("ready_pose_safe", "팔을 빨간 점 위쪽 약 8 cm 높이의 편안한 준비 자세(그리퍼 수평·열림, 카메라 선 안 꼬임)로 받치고 Enter"),
    ("wrist_horizontal_neutral", "손목(wrist_roll)을 카메라 선이 안 꼬이고 두 조가 바닥과 수평이 되게 맞추고 Enter"),
    ("gripper_cube_firm_grasp", "파란 25mm 큐브를 두 조 사이에 꽉 물린 상태에서 Enter (실제 파지 각도 확정)"),
    ("reach_red_dot_low", "그리퍼 두 조 끝을 빨간 기준점 바닥 바로 위(~1 cm)에 수평으로 맞춰 받치고 Enter"),
    ("reach_goal_center_low", "그리퍼 두 조 끝을 목표 중심(빨간 점에서 위로 2칸) 바닥 바로 위(~1 cm)까지 뻗어 받치고 Enter"),
)


def main() -> None:
    ap = argparse.ArgumentParser(description="Lab 410 Single-File All-in-One Field Data Collector")
    ap.add_argument("--camera", default="csi", help="'csi' (기본), '0' (USB), 또는 '/top_cam' (ROS2)")
    ap.add_argument("--no-flip", action="store_true", help="기본 180도 회전 비활성화 (실행 중 F로 전환 가능)")
    ap.add_argument("--out-zip", type=Path, default=Path.home() / "lab410_collected_data.zip")
    args = ap.parse_args()

    ts = datetime.now().strftime("lab410_%Y%m%d_%H%M%S")
    session = Path.home() / "lab410_data" / ts
    session.mkdir(parents=True, exist_ok=True)
    print(f"\n=== Lab 410 올인원 실측 수집기 (CSI 1회 오픈 · 6축 안전 한계 실측) ===\n저장 폴더: {session}\n", flush=True)

    arm = ArmBridge()
    has_joints = arm.start()
    print(
        f"  - ROS 2 /real/joint_states : {'[연결됨 — 6축 실시간 읽기 OK]' if has_joints else '[미연결 — 카메라 수집만 진행 (터미널 1 arm_io_node.py 켜면 6축도 수집)]'}",
        flush=True,
    )

    cam = PersistentCamera(args.camera, flip_180=(not args.no_flip), ros_node=arm.node)
    hsv_lo, hsv_hi = DEFAULT_HSV_LOW, DEFAULT_HSV_HIGH
    H_board: np.ndarray | None = None
    measured_limits: dict = {}
    ref_poses: dict = {}

    try:
        # ---- Stage 1: Orientation check (F toggles 180 in software — zero CSI reopen!) ----
        print("\n[1/7] 카메라 방향 확인 — 로봇팔 베이스가 '화면 맨 아래쪽'에 오게 맞추세요 (F=180도 회전, SPACE/Enter=확정).")
        win = "Stage 1: Check Orientation (F: flip 180, SPACE/ENTER: OK)"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win, 960, 720)
        try:
            while True:
                small, _ = cam.read()
                view = draw_banner(
                    small,
                    f"Stage 1: Robot base at BOTTOM? (flip_180={cam.flip_180})",
                    "F: Flip 180 deg | SPACE or ENTER: Confirm | ESC: Quit",
                )
                cv2.arrowedLine(view, (560, 440), (560, 380), (0, 255, 0), 2)
                cv2.putText(view, "+X", (568, 392), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
                cv2.arrowedLine(view, (560, 440), (500, 440), (255, 220, 0), 2)
                cv2.putText(view, "+Y", (470, 446), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 220, 0), 2)
                cv2.imshow(win, view)
                k = cv2.waitKey(25) & 0xFF
                if k in (ord("f"), ord("F")):
                    cam.flip_180 = not cam.flip_180
                elif k in (32, 13):
                    break
                elif k == 27 or window_closed(win):
                    raise KeyboardInterrupt
        finally:
            cv2.destroyWindow(win)

        save_json(session / "env.json", {
            "host": platform.node(),
            "python": sys.executable,
            "camera": args.camera,
            "flip_180": cam.flip_180,
            "has_ros_joints": has_joints,
            "wall_time": datetime.now().astimezone().isoformat(),
        })

        # ---- Stage 2: Empty board 1080p + 60mm checker 5-pt homography ----
        print("\n[2/7] 빈 작업판 원본 촬영 & 60mm 체커보드 5점 보정 (로봇팔·큐브 치우고 Enter, s=건너뛰기)")
        if input("  선택 [Enter=시작 / s=건너뛰기]: ").strip().lower() != "s":
            while True:
                bdir = session / "01_empty_board"
                bdir.mkdir(exist_ok=True)
                last_small = None
                for i in range(3):
                    small, native = cam.read()
                    last_small = small
                    save_png(bdir / f"board_native_{i+1}.png", native)
                    time.sleep(0.25)
                save_png(bdir / "board_640.png", last_small)
                print("  1080p 빈 작업판 3장 저장 완료! 60mm 체커보드 교차점 5곳을 순서대로 클릭 → C 하세요.")
                pts = []
                for idx, (lbl, x, y) in enumerate(BOARD_RECT_5PT, 1):
                    print(f"    -> {lbl}", flush=True)
                    pts.append(click_one_point(last_small, f"Board {idx}/5: X={x*1000:.0f}mm Y={y*1000:+.0f}mm"))
                try:
                    H_board, errs = fit_homography(pts, [[x, y] for _, x, y in BOARD_RECT_5PT], max_err_mm=8.0)
                    save_json(session / "board_h.json", {
                        "H": H_board.tolist(), "flip_180": cam.flip_180,
                        "points_px": pts, "points_xy_m": [[x, y] for _, x, y in BOARD_RECT_5PT], "fit_mm": errs,
                    })
                    print(f"  [통과] 작업판 평면 보정 완료 | 최대 잔차 {max(errs):.2f} mm")
                    if input("  유지할까요? [Enter=다음 / r=다시 찍기]: ").strip().lower() == "r":
                        continue
                    break
                except ValueError as exc:
                    print(f"  [보정 실패] {exc}")
                    if input("  다시 찍을까요? [Enter=재시도 / s=건너뛰기]: ").strip().lower() == "s":
                        break

        # ---- Stage 3: 1-click Auto Blue Cube HSV ----
        print("\n[3/7] 파란 큐브 1클릭 자동 HSV 추출 (왼쪽 창 파란 큐브 1~3번 클릭 -> S 저장 -> Q 다음, 귀찮으면 s 건너뛰기)")
        if input("  선택 [Enter=창 열기 / s=기본값 유지]: ").strip().lower() != "s":
            win = "Stage 3: Click BLUE CUBE (1-3 clicks = Auto HSV) | R: Reset | S: Save | Q: Next"
            cv2.namedWindow(win, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(win, 1280, 620)
            clicks_hsv: list[tuple[int, int]] = []
            last_bgr = {"frame": None}

            def _on_click_hsv(ev, x, y, flags, param):
                nonlocal hsv_lo, hsv_hi
                if ev == cv2.EVENT_LBUTTONDOWN and x < 640 and last_bgr["frame"] is not None:
                    clicks_hsv.append((int(x), int(y)))
                    hsv_lo, hsv_hi = auto_hsv_from_clicks(last_bgr["frame"], clicks_hsv)
                    print(f"  [자동 계산 #{len(clicks_hsv)}] 클릭=({x},{y}) -> low={hsv_lo} high={hsv_hi}", flush=True)

            cv2.setMouseCallback(win, _on_click_hsv)
            saved_flag = False
            try:
                while True:
                    small, _ = cam.read()
                    last_bgr["frame"] = small
                    det = detect_cube(small, hsv_lo, hsv_hi, H_board)
                    left = draw_guides(small, H_board)
                    for cx, cy in clicks_hsv:
                        cv2.circle(left, (cx, cy), 4, (0, 255, 255), -1)
                    if det["valid"]:
                        u, v = int(round(det["uv"][0])), int(round(det["uv"][1]))
                        cv2.circle(left, (u, v), 8, (0, 255, 0), 2)
                        st = f"AUTO HSV OK | area={det['area_px']:.0f}px (clicks={len(clicks_hsv)})"
                    else:
                        st = "CLICK on BLUE CUBE in left image to auto-compute HSV"
                    left = draw_banner(left, st, "CLICK cube -> S: Save | R: Reset | Q: Next" + (" [SAVED]" if saved_flag else ""))
                    right = draw_banner(cv2.cvtColor(det["mask"], cv2.COLOR_GRAY2BGR), "Mask: ONLY blue cube WHITE", f"lo={hsv_lo} hi={hsv_hi}")
                    cv2.imshow(win, np.hstack([left, right]))
                    k = cv2.waitKey(25) & 0xFF
                    if k in (ord("r"), ord("R")):
                        clicks_hsv.clear()
                        hsv_lo, hsv_hi = DEFAULT_HSV_LOW, DEFAULT_HSV_HIGH
                        print("  [초기화] 기본값으로 되돌림", flush=True)
                    elif k in (ord("s"), ord("S")):
                        saved_flag = True
                        print(f"  [저장] HSV low={hsv_lo} high={hsv_hi}", flush=True)
                    elif k in (27, ord("q"), ord("Q")) or window_closed(win):
                        break
            finally:
                cv2.destroyWindow(win)
        (session / "hsv_active.yaml").write_text(
            yaml.safe_dump({
                "hsv_ranges": [{"low": list(hsv_lo), "high": list(hsv_hi)}],
                "min_area_px": DEFAULT_MIN_AREA, "max_area_px": DEFAULT_MAX_AREA,
            }, sort_keys=False),
            encoding="utf-8",
        )

        # ---- Stage 4: Static 10 shots (pos/yaw/height/lighting) + 2 Occlusion clips ----
        print("\n[4/7] 정지 파란 큐브 10컷(위치·45°·높이 0/25mm·조명/그림자) + 가림 2회 (창에서 SPACE=촬영, S=건너뛰기, Q=다음)")
        if input("  선택 [Enter=시작 / s=건너뛰기]: ").strip().lower() != "s":
            sdir = session / "02_static_vision"
            sdir.mkdir(exist_ok=True)
            win = "Stage 4: Static & Occlusion (SPACE: Capture, S: Skip, Q: Next Stage)"
            cv2.namedWindow(win, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(win, 960, 720)
            stop_s4 = False
            try:
                for idx, (tag, txy, is_occ, howto) in enumerate(STATIC_SHOTS, 1):
                    if stop_s4:
                        break
                    rep = 1
                    while True:
                        print(f"\n  [{idx}/{len(STATIC_SHOTS)} {tag}] {howto}", flush=True)
                        action = None
                        while action is None:
                            small, _ = cam.read()
                            det = detect_cube(small, hsv_lo, hsv_hi, H_board)
                            view = draw_guides(small, H_board, target_xy=txy, target_tag=tag)
                            if det["valid"]:
                                cv2.circle(view, (int(det["uv"][0]), int(det["uv"][1])), 7, (255, 100, 0), 2)
                                xy_s = f" xy=({det['xy_m'][0]*1000:.1f},{det['xy_m'][1]*1000:+.1f})mm" if det["xy_m"] else ""
                                info_s = f"CUBE OK area={det['area_px']:.0f}px{xy_s}"
                            else:
                                info_s = "NO CUBE DETECTED (raw PNG still saves!)"
                            view = draw_banner(view, f"{idx}/{len(STATIC_SHOTS)} {tag} | {info_s}", "SPACE: Record | S: Skip | Q: End Stage 4")
                            cv2.imshow(win, view)
                            k = cv2.waitKey(25) & 0xFF
                            if k in (32, 13):
                                action = "go"
                            elif k in (ord("s"), ord("S")):
                                action = "skip"
                            elif k in (27, ord("q"), ord("Q")) or window_closed(win):
                                action = "quit"
                        if action == "skip":
                            break
                        if action == "quit":
                            stop_s4 = True
                            break

                        stem = f"{tag}_r{rep}"
                        if is_occ:
                            print("  >>> 6초 가림 녹화 중 (2초 보임 -> 2초 가림 -> 2초 복귀)...", flush=True)
                            vw = cv2.VideoWriter(str(sdir / f"{stem}.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 20, (640, 480))
                            log = []
                            t0 = time.monotonic()
                            while time.monotonic() - t0 < 6.0:
                                sm, nat = cam.read()
                                if not log:
                                    save_png(sdir / f"{stem}_native.png", nat)
                                det = detect_cube(sm, hsv_lo, hsv_hi, H_board)
                                vw.write(sm)
                                log.append({
                                    "t_s": round(time.monotonic() - t0, 3),
                                    "valid": det["valid"], "uv": det["uv"], "xy_m": det["xy_m"], "area_px": det["area_px"],
                                })
                                cv2.imshow(win, draw_banner(sm, f"RECORDING OCCLUSION {time.monotonic()-t0:.1f}/6.0s", "Hold steady"))
                                cv2.waitKey(1)
                            vw.release()
                            save_json(sdir / f"{stem}.json", {"tag": tag, "frames": len(log), "valid": sum(r["valid"] for r in log), "log": log})
                            print(f"  [완료] {stem}: {sum(r['valid'] for r in log)}/{len(log)}프레임 검출")
                        else:
                            recs = []
                            for fi in range(15):
                                sm, nat = cam.read()
                                if fi == 0:
                                    save_png(sdir / f"{stem}_native.png", nat)
                                    save_png(sdir / f"{stem}_640.png", sm)
                                det = detect_cube(sm, hsv_lo, hsv_hi, H_board)
                                recs.append({"valid": det["valid"], "uv": det["uv"], "xy_m": det["xy_m"], "area_px": det["area_px"]})
                            valids = [r for r in recs if r["valid"]]
                            mean_xy = np.mean([r["xy_m"] for r in valids if r["xy_m"]], axis=0).tolist() if any(r["xy_m"] for r in valids) else None
                            save_json(sdir / f"{stem}.json", {
                                "tag": tag, "target_xy_m": list(txy), "valid": len(valids), "total": len(recs),
                                "mean_xy_m": mean_xy, "samples": recs,
                            })
                            xy_txt = f" | XY=({mean_xy[0]*1000:.1f}, {mean_xy[1]*1000:+.1f})mm" if mean_xy else ""
                            print(f"  [완료] {stem}: 검출 {len(valids)}/15{xy_txt}")

                        ans = input("  [Enter=다음 컷 / r=방금 컷 삭제·재촬영 / a=1컷 더 추가 / q=단계 끝]: ").strip().lower()
                        if ans == "r":
                            for fn in (f"{stem}_native.png", f"{stem}_640.png", f"{stem}.avi", f"{stem}.json"):
                                (sdir / fn).unlink(missing_ok=True)
                            print("  [삭제 완료] 다시 찍습니다.")
                            continue
                        if ans == "a":
                            rep += 1
                            continue
                        if ans == "q":
                            stop_s4 = True
                        break
            finally:
                cv2.destroyWindow(win)

        # ---- Stage 5: ALL 6 joints safe MIN/MAX one-by-one + 5 key reference poses (Torque OFF) ----
        if arm.get(max_age=2.0) is not None:
            print("\n[5/7 · A] 토크 OFF 6축 관절별 안전한 최소/최대 한계 하나씩 실측")
            print("  ※ 각 관절을 카메라 선·기구에 무리가 안 가는 안전한 양 끝으로 직접 꺾어놓고 Enter만 누르세요.")
            if input("  선택 [Enter=시작 / s=건너뛰기]: ").strip().lower() != "s":
                for idx, (jname, kor, end_a, end_b) in enumerate(JOINT_LIMIT_PROMPTS):
                    while True:
                        print(f"\n  === [{idx+1}/6] {jname} ({kor}) ===")
                        qa = wait_enter_showing_joint(arm, idx, f"① [{end_a}] 까지 안전하게 꺾어놓고 Enter (s=건너뛰기)")
                        if qa is None:
                            break
                        qb = wait_enter_showing_joint(arm, idx, f"② [{end_b}] 까지 안전하게 꺾어놓고 Enter (s=건너뛰기)")
                        if qb is None:
                            break
                        va, vb = float(qa[idx]), float(qb[idx])
                        lo_v, hi_v = (va, vb) if va <= vb else (vb, va)
                        measured_limits[jname] = {
                            "axis_index": idx,
                            "min_rad": round(lo_v, 4),
                            "max_rad": round(hi_v, 4),
                            "span_deg": round(float(np.rad2deg(hi_v - lo_v)), 1),
                            "end_a_label": end_a, "end_a_rad": round(va, 4),
                            "end_b_label": end_b, "end_b_rad": round(vb, 4),
                        }
                        print(
                            f"  -> [기록 완료] {jname}: min={lo_v:+.4f} rad ~ max={hi_v:+.4f} rad "
                            f"(가동 폭 {np.rad2deg(hi_v - lo_v):.1f}°)"
                        )
                        if input("  [Enter=다음 관절 / r=이 관절 다시 측정]: ").strip().lower() == "r":
                            measured_limits.pop(jname, None)
                            continue
                        break
                save_json(session / "03_safe_joint_limits.json", measured_limits)

            print("\n[5/7 · B] 토크 OFF 핵심 기준 자세 5종 실측 (준비 자세·수평 손목·파란 큐브 파지·목표 도달)")
            if input("  선택 [Enter=시작 / s=건너뛰기]: ").strip().lower() != "s":
                for key, desc in REF_POSES:
                    while True:
                        print(f"\n  [{key}] {desc}")
                        if input("  준비되면 Enter [s=건너뛰기]: ").strip().lower() == "s":
                            break
                        qs = [arm.get(max_age=1.0) for _ in range(10)]
                        qs = [q for q in qs if q is not None]
                        if not qs:
                            print("  [경고] /real/joint_states 미수신")
                            continue
                        q_med = np.median(qs, axis=0)
                        xyz, pitch = fk_pinch(q_med[:5])
                        ref_poses[key] = {
                            "q_rad": [round(float(v), 4) for v in q_med],
                            "fk_xyz_mm": [round(float(v * 1000.0), 2) for v in xyz],
                            "fk_pitch_deg": round(pitch, 1),
                        }
                        print(
                            "  -> 기록:",
                            " ".join(f"{n[:4]}={v:+.3f}" for n, v in zip(JOINT_NAMES, q_med)),
                            f"| FK=({xyz[0]*1000:.1f},{xyz[1]*1000:+.1f},Z={xyz[2]*1000:.1f})mm",
                        )
                        if input("  [Enter=다음 / r=다시 측정]: ").strip().lower() == "r":
                            ref_poses.pop(key, None)
                            continue
                        break
                save_json(session / "03_reference_poses.json", ref_poses)

            # ---- Stage 6: 6-point cube-touch calibration + optional 10s human demo ----
            print("\n[6/7] 토크 OFF 6점 큐브-터치 핸드아이 보정 (5점 적합 + 6번 독립 검증 · 일직선 회피)")
            print("  ※ 팔의 두 조는 반드시 카메라 선이 안 꼬인 정상 수평(wrist_roll ≈ +1.56 rad)으로 맞추세요!")
            if input("  선택 [Enter=시작 / s=건너뛰기]: ").strip().lower() != "s":
                tdir = session / "04_touch_calibration"
                tdir.mkdir(exist_ok=True)
                while True:
                    rows = []
                    for idx, (lbl, tag, gxy) in enumerate(TOUCH_6PT, 1):
                        print(f"\n  --- [{lbl}] ---")
                        input("  ① 팔을 시야 밖으로 치우고 파란 큐브를 해당 자리에 0°로 놓은 뒤 Enter: ")
                        sm, nat = cam.read()
                        save_png(tdir / f"touch_{idx}_native.png", nat)
                        save_png(tdir / f"touch_{idx}_640.png", sm)
                        print("  ② 창에서 파란 큐브 윗면 정중앙을 클릭 → C")
                        px = click_one_point(sm, f"Touch {idx}/6 ({tag}): Click BLUE CUBE top center")
                        input("  ③ 토크 OFF 팔을 손으로 받쳐 두 조를 수평(선 안 꼬임)으로 큐브 양옆에 딱 대고 Enter: ")
                        qs = [arm.get(max_age=1.0) for _ in range(10)]
                        qs = [q for q in qs if q is not None]
                        q_med = np.median(qs, axis=0)
                        xyz, pitch = fk_pinch(q_med[:5])
                        rows.append({
                            "index": idx, "label": lbl, "pixel": px,
                            "q_rad": [round(float(v), 4) for v in q_med],
                            "fk_xyz_m": [round(float(v), 5) for v in xyz],
                            "pitch_deg": round(pitch, 1),
                        })
                        print(
                            f"     -> 기록: uv={px} | FK=({xyz[0]*1000:.1f},{xyz[1]*1000:+.1f},Z={xyz[2]*1000:.1f})mm | roll={q_med[4]:+.2f}"
                        )
                    try:
                        H_t, errs = fit_homography([r["pixel"] for r in rows[:5]], [r["fk_xyz_m"][:2] for r in rows[:5]], max_err_mm=12.0)
                        p6 = H_t @ np.array([rows[5]["pixel"][0], rows[5]["pixel"][1], 1.0])
                        p6_xy = p6[:2] / p6[2]
                        holdout_mm = float(np.linalg.norm(p6_xy - np.array(rows[5]["fk_xyz_m"][:2])) * 1000.0)
                        save_json(session / "touch_h.json", {
                            "H": H_t.tolist(), "flip_180": cam.flip_180,
                            "goal_center_robot_xy": rows[4]["fk_xyz_m"][:2],
                            "fit_mm": errs, "holdout_mm": round(holdout_mm, 3), "samples": rows,
                        })
                        print(f"\n  [터치 보정 결과] 5점 최대 오차={max(errs):.2f} mm | 6번 독립 검증 오차={holdout_mm:.2f} mm")
                    except ValueError as exc:
                        print(f"  [보정 실패] {exc}")
                    if input("  [Enter=완료 / r=6점 다시 측정]: ").strip().lower() == "r":
                        continue
                    break

            print("\n[보너스 · 토크 OFF] 손으로 큐브 집어 목표에 놓기 1회(10초) 동기화 녹화 (상단 영상 + 6축 궤적)")
            if input("  녹화할까요? [Enter=녹화 / s=건너뛰기]: ").strip().lower() != "s":
                ddir = session / "05_human_demo"
                ddir.mkdir(exist_ok=True)
                vw = cv2.VideoWriter(str(ddir / "demo_top.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 20, (640, 480))
                traj = []
                print("  >>> 10초 녹화 시작! 손으로 로봇팔을 움직여 파란 큐브를 집어 목표에 내려놓아 보세요...", flush=True)
                t0 = time.monotonic()
                while time.monotonic() - t0 < 10.0:
                    sm, _ = cam.read()
                    det = detect_cube(sm, hsv_lo, hsv_hi, H_board)
                    q = arm.get(max_age=0.5)
                    vw.write(sm)
                    traj.append({
                        "t_s": round(time.monotonic() - t0, 3),
                        "q_rad": [round(float(v), 4) for v in q] if q is not None else None,
                        "cube_valid": det["valid"], "cube_uv": det["uv"], "cube_xy_m": det["xy_m"],
                    })
                    time.sleep(0.03)
                vw.release()
                save_json(ddir / "demo_traj.json", traj)
                print(f"  [완료] 10초 시연 기록 ({len(traj)}스텝) 저장 완료!")

            # ---- Stage 7 (OPTIONAL Torque-ON): Tiny +-0.05 rad (~2.9 deg) response check around CURRENT pose ----
            print("\n[7/7 · 선택 · 토크 ON] 현재 자세 기준 ±0.05 rad(약 2.9°) 미세 서보 응답·유격 계측")
            print("  ※ 강제 자세 이동 없음! 지금 들고 있는 자세 그대로에서 각 축만 3°씩 살짝 왕복합니다 (5단계 실측 안전 한계 내).")
            if input("  실행할까요? [s 또는 Enter=건너뛰기 / run=토크 ON 미세 계측 실행]: ").strip().lower() == "run":
                safe_lo, safe_hi = build_safe_bounds(measured_limits)
                pdir = session / "06_micro_servo_probe"
                pdir.mkdir(exist_ok=True)
                input("  팔을 작업판에서 12 cm 이상 띄우고 중앙에 수평으로 받친 뒤 Enter (아직 토크 OFF): ")
                q0 = arm.get(max_age=1.0)
                if q0 is None:
                    print("  [오류] /real/joint_states 미수신으로 건너뜁니다.")
                else:
                    if not arm.set_torque(True):
                        print("  [오류] /robot/set_torque ON 실패로 건너뜁니다.")
                    else:
                        try:
                            input("  >>> 토크 ON 완료! 손을 완전히 치운 뒤 Enter (이상 시 즉시 Ctrl+C): ")
                            base = arm.get(max_age=1.0)
                            if base is None:
                                base = q0.copy()
                            vw = cv2.VideoWriter(str(pdir / "probe_top.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 20, (640, 480))
                            plog = []
                            t0 = time.monotonic()
                            # Tiny +-0.05 rad step per axis strictly clamped inside safe_lo..safe_hi
                            for ax, jname in enumerate(JOINT_NAMES):
                                for delta, tag in ((+0.05, "pos"), (0.0, "ret1"), (-0.05, "neg"), (0.0, "ret2")):
                                    tgt = base.copy()
                                    tgt[ax] = float(np.clip(base[ax] + delta, safe_lo[ax], safe_hi[ax]))
                                    arm.publish_target(tgt)
                                    t_cmd = time.monotonic() - t0
                                    print(f"    -> {jname}_{tag} (target={tgt[ax]:+.3f} rad)", flush=True)
                                    end_s = time.monotonic() + 0.85
                                    while time.monotonic() < end_s:
                                        sm, _ = cam.read()
                                        vw.write(sm)
                                        qm = arm.get(max_age=0.5)
                                        plog.append({
                                            "t_s": round(time.monotonic() - t0, 4),
                                            "phase": f"{jname}_{tag}", "cmd_t_s": round(t_cmd, 4),
                                            "target_rad": [round(float(v), 4) for v in tgt],
                                            "meas_rad": [round(float(v), 4) for v in qm] if qm is not None else None,
                                        })
                                        time.sleep(0.04)
                            vw.release()
                            save_json(pdir / "micro_probe.json", {
                                "base_rad": [round(float(v), 4) for v in base],
                                "safe_lo": [round(float(v), 4) for v in safe_lo],
                                "safe_hi": [round(float(v), 4) for v in safe_hi],
                                "samples": plog,
                            })
                            print(f"  [완료] 6축 미세 응답 계측 ({len(plog)}샘플) 저장 완료!")
                        finally:
                            try:
                                cur_q = arm.get(max_age=1.0)
                                if cur_q is not None:
                                    arm.publish_target(cur_q)
                            except Exception:
                                pass
                            try:
                                input("  >>> [안전] 이동 정지! 한 손으로 로봇팔을 단단히 받친 뒤 Enter (토크 OFF, 즉시 해제=Ctrl+C): ")
                            finally:
                                arm.set_torque(False)
                                print("  [토크 OFF 완료]")
        else:
            print("\n  [참고] /real/joint_states 미수신 — Stage 5~7을 건너뜁니다. (터미널 1 arm_io_node.py 실행 후 재실행하면 6축도 수집)")

        # ---- Final Stage: Ending empty board check (camera drift check) ----
        print("\n[마무리] 종료 빈 작업판 1장 촬영 (카메라가 흔들리지 않았는지 대조, 큐브·팔 치우고 Enter / s=건너뛰기)")
        if input("  선택 [Enter=촬영 / s=건너뛰기]: ").strip().lower() != "s":
            sm, nat = cam.read()
            save_png(session / "07_end_empty_board_native.png", nat)
            save_png(session / "07_end_empty_board_640.png", sm)
            print("  [완료] 종료 빈 작업판 저장 완료!")

    except KeyboardInterrupt:
        print("\n[중단] 지금까지 수집한 데이터를 ZIP으로 묶습니다...")
        try:
            if has_joints:
                arm.set_torque(False)
        except Exception:
            pass
    finally:
        cam.release()
        cv2.destroyAllWindows()
        arm.close()
        zip_path = pack_session(session, args.out_zip)
        print("\n" + "=" * 70)
        print("  [수집 완료] 최종 결과 ZIP (이 파일 1개만 가져오세요):")
        print(f"    {zip_path}  ({zip_path.stat().st_size / (1024*1024):.2f} MB | CRC OK)")
        print("=" * 70, flush=True)


if __name__ == "__main__":
    main()
