"""수정한 jetson_runner.run_ros2_live 코드를 그대로 돌리되, ROS·카메라·시간을 가짜로 바꿔 시뮬 로봇을 실물처럼 구동한다.
사용법: fake_ros_sim.py <model_kit_dir> <seed> <lift> <elbow> <wflex> [duration]
  RUNNER_DIR: 실행기(jetson_runner.py)가 있는 폴더, 기본값은 저장소의 jetson_kit
  CUBE_PLACE="x,y,yaw": 큐브 시작 위치를 지정 (가장자리 검사용)"""
import sys, types, json, tempfile, shutil, numpy as np, mujoco
from pathlib import Path
KIT = Path(sys.argv[1]); seed = int(sys.argv[2])
q_fold = np.array([0.0, float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]), 1.62, 0.05])
duration = float(sys.argv[6]) if len(sys.argv) > 6 else 30.0
import os
REPO = Path(__file__).resolve().parents[1]
RUNNER = Path(os.environ.get("RUNNER_DIR") or str(REPO / "jetson_kit"))
sys.path.insert(0, str(RUNNER)); sys.path.insert(1, str(REPO))
import src.env as E
if os.environ.get("ROOT_CAM"):
    E.ROOT = Path(os.environ["ROOT_CAM"])  # 손목 카메라 모듈 상자(보이기만 함)를 붙인 config/, models/ 폴더

env = E.PickPlaceEnv(vision_mode="rgb")
_pl = os.environ.get("CUBE_PLACE"); env.reset(seed=seed, options={"placement": tuple(float(v) for v in _pl.split(","))} if _pl else None)
m, d = env.model, env.data
if os.environ.get("RIGID"):
    # 실물처럼 단단한 큐브 접촉 (집게가 약 0.12 rad에서 멈춤; 기본 부드러운 접촉은 0.04~0.06까지 파고듦)
    g = env.cube_gid; m.geom_solref[g] = [0.005, 1.0]; m.geom_solimp[g, :3] = [0.985, 0.995, 0.0005]; m.geom_priority[g] = 1
ARM_VEL = np.array([0.35, 0.35, 0.35, 0.45, 0.55, 0.60])
# 가짜 실물: 엔코더 읽음값 = 시뮬 관절 + TRUE_BIAS (관절 영점이 시뮬과 다른 로봇)
TRUE_BIAS = np.array([float(v) for v in os.environ.get("TRUE_BIAS", "0,0,0,0,0,0").split(",")])
RUNNER_BIAS = np.array([float(v) for v in os.environ.get("RUNNER_BIAS", "0,0,0,0,0,0").split(",")])
CAM_FRAME = os.environ.get("CAM_FRAME", "virtual")
state = {"t": 0.0, "target": q_fold.copy(), "cmd": q_fold.copy(), "contacts_cube_pre": 0}
d.qpos[:6] = q_fold; d.qvel[:] = 0; d.ctrl[:6] = q_fold; mujoco.mj_forward(m, d)
for _ in range(int(0.5 / m.opt.timestep)):
    mujoco.mj_step(m, d)
cube_start = d.geom_xpos[env.cube_gid].copy()

VIDEO = os.environ.get("VIDEO_OUT")
writer = None
if VIDEO:
    import imageio.v2 as imageio
    from src.evaluate import _annotate_frame
    writer = imageio.get_writer(VIDEO, fps=20, codec="libx264", quality=8, macro_block_size=1)
PHASE_KO = {"wait": "WAIT", "observe": "OBSERVE (folded, find cube)", "unfold": "UNFOLD (scripted path)", "policy": "RL POLICY",
            "success": "SUCCESS -> stop policy", "return": "RETURN to folded pose", "done": "DONE (back to folded pose)"}
state["phase"] = "wait"; state["next_frame"] = 0.0
def _frame():
    top = env.render(camera="top_view", width=640, height=480); side = env.render(camera="side_view", width=640, height=480)
    c = d.geom_xpos[env.cube_gid]
    lines = [f"Seed {seed} | t={state['t']:5.2f}s | Phase: {PHASE_KO.get(state['phase'], state['phase'])}",
             f"Cube ({c[0]*1000:5.1f}, {c[1]*1000:+5.1f}, {c[2]*1000:4.1f}) mm | Grip {d.qpos[5]:.2f} rad | lift {d.qpos[1]:+.2f} elbow {d.qpos[2]:+.2f} wrist {d.qpos[3]:+.2f}"]
    writer.append_data(_annotate_frame(top, side, lines))
def advance(dt):
    n = max(1, int(round(dt / m.opt.timestep)))
    for _ in range(n):
        state["cmd"] = state["cmd"] + np.clip(state["target"] - state["cmd"], -ARM_VEL * m.opt.timestep, ARM_VEL * m.opt.timestep)
        d.ctrl[:6] = state["cmd"]
        mujoco.mj_step(m, d)
        state["t"] += m.opt.timestep
        if writer is not None and state["t"] >= state["next_frame"]:
            _frame(); state["next_frame"] += 0.05

# ---- fake time ----
ft = types.SimpleNamespace(monotonic=lambda: state["t"], perf_counter=lambda: state["t"], time=lambda: state["t"],
                           sleep=lambda s: advance(s) if s > 0 else None)
# ---- fake rclpy / sensor_msgs ----
class JointState:
    def __init__(self):
        self.header = types.SimpleNamespace(stamp=None); self.name = []; self.position = []; self.velocity = []
class Pub:
    def publish(self, msg):
        q = np.array(msg.position, dtype=np.float64) - TRUE_BIAS
        state["target"] = q
        state.setdefault("pubs", []).append(q.copy())
class Node:
    def __init__(self): self.subs = []
    def create_subscription(self, typ, topic, cb, qos): self.subs.append(cb)
    def create_publisher(self, typ, topic, qos): return Pub()
    def get_clock(self): return types.SimpleNamespace(now=lambda: types.SimpleNamespace(to_msg=lambda: None))
    def destroy_node(self): pass
NODE = Node()
def spin_once(node, timeout_sec=0.0):
    advance(max(timeout_sec, m.opt.timestep))
    msg = JointState(); msg.name = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
    msg.position = [float(v) for v in d.qpos[:6] + TRUE_BIAS]; msg.velocity = [float(v) for v in d.qvel[:6]]
    for cb in node.subs: cb(msg)
rclpy = types.ModuleType("rclpy"); rclpy.init = lambda: None; rclpy.create_node = lambda name: NODE
rclpy.spin_once = spin_once; rclpy.shutdown = lambda: None
sm = types.ModuleType("sensor_msgs"); smm = types.ModuleType("sensor_msgs.msg"); smm.JointState = JointState; sm.msg = smm
sys.modules["rclpy"] = rclpy; sys.modules["sensor_msgs"] = sm; sys.modules["sensor_msgs.msg"] = smm

import jetson_runner as JR
JR.time = ft
import builtins
def _jr_print(*a, **k):
    msg = " ".join(str(x) for x in a)
    for tag, ph in (("[OBSERVE] 팔을", "observe"), ("[UNFOLD]", "unfold"), ("[START]", "policy"), ("[SUCCESS]", "success"), ("[RETURN]", "return")):
        if msg.startswith(tag): state["phase"] = ph
    builtins.print(*a, **k)
JR.print = _jr_print
class FakeCam:
    def __init__(self, *a, **k): pass
    def read(self):
        advance(0.0)  # no time cost
        return True, env.render(camera="top_view")[:, :, ::-1].copy()
    def release(self): pass
class FakeDet:
    def __init__(self, *a, **k): pass
    def detect(self, rgb, roi_xyxy=None):
        det = env.rgb_detector.detect(rgb, roi_xyxy=roi_xyxy)
        if CAM_FRAME == "raw" and det.valid:
            # 보정 안 된 큐브-터치 보정: 큐브 위치에 턱을 댄 자세의 (엔코더 읽음값) FK xy를 돌려준다
            q5, _ = KIN.solve_ik(np.array([det.xy_m[0], det.xy_m[1], 0.010]), np.deg2rad(45.0), np.array(q_fold[:5]) * 0 + np.array([0.0, -0.1, 0.95, 0.0, 1.62]), max_iters=80)
            import dataclasses; det = dataclasses.replace(det, xy_m=KIN.fk(q5 + TRUE_BIAS[:5])[0][:2].copy())
        if state["t"] < FAIL_HSV_S and det.valid:
            import dataclasses; det = dataclasses.replace(det, valid=False)  # 측면 조명으로 HSV가 실패하는 상황 흉내
        return det
FAIL_HSV_S = float(os.environ.get("FAIL_HSV_S", "0"))
YOLO_FAKE = os.environ.get("YOLO_FAKE")  # "1": 정상, "miss": 큐브 못 찾음
class _T:
    def __init__(self, a): self.a = np.asarray(a)
    def cpu(self): return self
    def numpy(self): return self.a
class FakeYOLO:
    # 실제 화면 픽셀 박스를 돌려준다 (v9 실행기가 YOLO 박스 안에서 HSV로 중심을 보정하므로 픽셀이 실제 화면과 맞아야 함)
    names = {0: "cube1", 1: "cube2", 2: "tip"}
    HALF_PX = 14.0
    def __init__(self, *a, **k): self.calls = 0
    def predict(self, bgr, **k):
        self.calls += 1
        rows = []
        if float(np.asarray(bgr).max()) > 0 and YOLO_FAKE != "miss":
            det = env.rgb_detector.detect(np.ascontiguousarray(np.asarray(bgr)[:, :, ::-1]))  # 실물 YOLO도 HSV와 0.3~2.7 mm 차이 (카메라 시차 포함)
            if det.valid:
                rng = np.random.default_rng(self.calls)
                rows.append((1, 0.85, np.asarray(det.uv_px[:2], dtype=np.float64) + rng.normal(0, 1.5, 2)))
            rows.append((0, 0.91, env.cam_model.project(np.array([0.440, -0.140, env.cube_top_z]))))   # 흰 상자 속 빨간 큐브 (시작 구역 밖)
            rows.append((2, 0.70, env.cam_model.project(np.array([0.300, 0.050, env.cube_top_z]))))    # tip
        if not rows:
            return [types.SimpleNamespace(boxes=None)]
        h = self.HALF_PX
        boxes = [[uv[0] - h, uv[1] - h, uv[0] + h, uv[1] + h] for _, _, uv in rows]
        b = types.SimpleNamespace(cls=_T([r[0] for r in rows]), conf=_T([r[1] for r in rows]), xyxy=_T(boxes))
        class _B(types.SimpleNamespace):
            def __len__(self): return len(rows)
        return [types.SimpleNamespace(boxes=_B(cls=b.cls, conf=b.conf, xyxy=b.xyxy))]
class FakeH:
    def pixel_to_plane_xy(self, uv, plane_z=0.0):
        return env.cam_model.pixel_to_plane_xy(np.asarray(uv, dtype=np.float64), env.cube_top_z)
if YOLO_FAKE:
    ul = types.ModuleType("ultralytics"); ul.YOLO = FakeYOLO; sys.modules["ultralytics"] = ul
KIN = JR.ArmKinematics(np.full(6, -3.0), np.full(6, 3.0))
JR.TopCameraSource = FakeCam
JR.OpenCVCubeDetector = FakeDet
JR.HomographyMapper = types.SimpleNamespace(load=lambda p: FakeH() if YOLO_FAKE else None)
tmp = Path(tempfile.mkdtemp(prefix="fold_kit_"))
(tmp / "config").mkdir(); shutil.copy(RUNNER / "config/joints.yaml", tmp / "config/joints.yaml")
hom = tmp / "h.json"; hom.write_text("{}")
JR.KIT = tmp
ctrl = JR.PolicyController(KIT); ctrl.base_real_minus_sim[:] = RUNNER_BIAS; ctrl.set_board_alignment(0.0)
args = types.SimpleNamespace(homography=hom, no_board_align=True, hsv_config=KIT / "config/hsv_default.yaml", detector="opencv",
                             camera="csi", flip_method=2, duration=duration, auto_start=True, show=False, no_record=False,
                             no_return_home=False, no_success_stop=bool(os.environ.get("NO_SUCCESS_STOP")), no_grip_cap=bool(os.environ.get("NO_GRIP_CAP")), bundle=KIT,
                             yolo_check=bool(YOLO_FAKE), yolo_model=Path("fake_vision_pose.pt"), yolo_track=bool(os.environ.get("YOLO_TRACK")), yolo_track_sync_every=int(os.environ.get("YOLO_TRACK_SYNC", "1")), edge_rot_max_deg=float(os.environ.get("EDGE_MAX_DEG", "2.578")))
if os.environ.get("SUCCESS_SHRINK_MM"):
    args.success_shrink_mm = float(os.environ["SUCCESS_SHRINK_MM"])
if os.environ.get("HOLD_SHIFT_MM"):
    args.hold_shift_mm = float(os.environ["HOLD_SHIFT_MM"])
if os.environ.get("VISION"):
    args.vision = os.environ["VISION"]
for _k, _a, _f in (("LOOP_DT", "loop_dt", str), ("EDGE_FAR_DEG", "edge_rot_far_max_deg", float), ("STALL_S", "stall_explore_s", float)):
    if os.environ.get(_k):
        setattr(args, _a, _f(os.environ[_k]))  # 이전 실행기(옵션이 있던 판)와 비교할 때만 씀
if os.environ.get("AIM_MM"):
    args.aim_offset_mm = [float(v) for v in os.environ["AIM_MM"].split(",")]
# record cube state at end of policy phase by wrapping plan_joint_path (first call during return)
orig_plan = JR.plan_joint_path
policy_end = {}
def plan_wrap(*a, **k):
    if "cube" not in policy_end and state["t"] > 5.0 and len(state.get("pubs", [])) > 0 and np.max(np.abs(np.asarray(a[0]) - q_fold)) > 0.3:
        policy_end["cube"] = d.geom_xpos[env.cube_gid].copy(); policy_end["rot"] = d.geom_xmat[env.cube_gid].reshape(3, 3).copy(); policy_end["t"] = state["t"]
    return orig_plan(*a, **k)
JR.plan_joint_path = plan_wrap
# 펴는 동안 큐브가 밀렸는지 확인하려고 큐브 위치를 계속 기록
advance(float(os.environ.get("JITTER_S", "0")) or 0.0) if float(os.environ.get("JITTER_S", "0")) > 0 else None  # 시작 시각을 조금 늦춰 결과가 얼마나 흔들리는지 확인
if os.environ.get("DEBUG_POST"):
    _orig_step = ctrl.step
    _dbg = {"n": 0}
    def _step_dbg(q, qd, xy, dt=None):
        _dbg["n"] += 1
        if _dbg["n"] % 4 == 0:
            c = d.geom_xpos[env.cube_gid].copy(); cam = env.cam_model.origin; top = c[2] + float(env.cube_half[2])
            m_xy = c[:2].copy()
            if top - env.cube_top_z > 1e-5:
                tr = (cam[2] - env.cube_top_z) / (cam[2] - top); m_xy = cam[:2] + (c[:2] - cam[:2]) * tr
            _, _, gm, _ = ctrl.kin.jaw_pads(q)
            cc, _ = JR.held_cube_obs_xy(ctrl.kin, np.asarray(q))
            builtins.print(f"    DBG c=({cc[0]*1e3:5.1f},{cc[1]*1e3:+5.1f},{cc[2]*1e3:4.1f})", end="")
            builtins.print(f"    DBG t={state['t']:6.2f} obs=({xy[0]*1e3:5.1f},{xy[1]*1e3:+5.1f}) sim_meas=({m_xy[0]*1e3:5.1f},{m_xy[1]*1e3:+5.1f}) true=({c[0]*1e3:5.1f},{c[1]*1e3:+5.1f},{c[2]*1e3:4.1f}) gap=({gm[0]*1e3:5.1f},{gm[1]*1e3:+5.1f},{gm[2]*1e3:4.1f}) jaw={q[5]:.2f}")
        return _orig_step(q, qd, xy, dt=dt)
    ctrl.step = _step_dbg
if os.environ.get("ORACLE_HOLD"):
    # 실물처럼 쥔 큐브 추정이 정확한 경우 (ddd3 실물: 놓을 때 추정 오차 0.5~5 mm): 쥔 큐브 위치를 정답으로 넣는다
    def _oracle_hold(kin, q6, local=None):
        c = d.geom_xpos[env.cube_gid].copy(); cam = env.cam_model.origin; top = c[2] + float(env.cube_half[2]); xy = c[:2].copy()
        if top - env.cube_top_z > 1e-5 and cam[2] > c[2] + 0.05:
            tr = (cam[2] - env.cube_top_z) / (cam[2] - top); xy = cam[:2] + (c[:2] - cam[:2]) * tr
        return c, xy
    JR.held_cube_obs_xy = _oracle_hold
_loc = []
if os.environ.get("LOCAL_DBG"):
    _orig_step2 = ctrl.step
    def _step_loc(q, qd, xy, dt=None):
        c = d.geom_xpos[env.cube_gid]
        if q[5] < 0.2 and c[2] > 0.020:
            _, _, gm, _ = ctrl.kin.jaw_pads(np.asarray(q)); _, _, _, Rg = ctrl.kin.fk(np.asarray(q)[:5])
            _loc.append(Rg.T @ (c - gm))
        return _orig_step2(q, qd, xy, dt=dt)
    ctrl.step = _step_loc
JR.run_ros2_live(args, ctrl, dry_run=False)
if _loc: builtins.print(f"[LOCAL] n={len(_loc)} mean={np.round(np.mean(_loc, axis=0)*1e3, 2)} std={np.round(np.std(_loc, axis=0)*1e3, 2)} mm")
cube_end = d.geom_xpos[env.cube_gid].copy()
if writer is not None:
    state["phase"] = "done"
    for _ in range(20): _frame()
    writer.close()
g = env.goal.center; hw = env.goal.half_width
from src.task_metrics import cube_corners_and_footprint
def in_goal(c, rot=None):
    # 규정: 큐브 밑면 전체가 50 mm 정사각형 안 (시뮬 환경과 같은 꼭짓점 판정)
    rot = d.geom_xmat[env.cube_gid].reshape(3, 3) if rot is None else rot
    _, fp = cube_corners_and_footprint(c, rot, env.cube_half, env.goal.up)
    return bool(env.goal.footprint_margin(fp) >= 0.0 and c[2] < 0.03)
def in_goal_center(c): return bool(np.all(np.abs(c[:2] - g[:2]) <= hw) and c[2] < 0.03)
pe = policy_end.get("cube", cube_end); pe_rot = policy_end.get("rot")
print(f"[SIM] seed {seed} 접힘 {np.round(q_fold[1:4],2)} | 큐브 시작 ({cube_start[0]*1e3:.0f},{cube_start[1]*1e3:+.0f}) | "
      f"정책 끝 ({pe[0]*1e3:.0f},{pe[1]*1e3:+.0f},{pe[2]*1e3:.0f}) 목표안={in_goal(pe, pe_rot)} 중심만={in_goal_center(pe)} | 복귀 후 ({cube_end[0]*1e3:.0f},{cube_end[1]*1e3:+.0f}) 목표안={in_goal(cube_end)} | "
      f"최종 관절 {np.round(d.qpos[:6],2)} | 로그 {tmp}/logs")
