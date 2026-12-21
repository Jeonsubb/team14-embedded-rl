"""실물 영상 마지막(복귀 뒤, 가림 없음) 프레임에서 큐브 실제 위치를 HSV로 다시 찾아, 러너가 놓을 때 고정한 추정과 비교한다.
사용: real_final_pos.py <kit_dir> <homography.json> <trial.csv>...  (영상은 같은 이름 .mp4)"""
import sys, csv, json
from pathlib import Path
import numpy as np, cv2
KIT = Path(sys.argv[1]); sys.path.insert(0, str(KIT))
import jetson_runner as JR
from vision import HomographyMapper, OpenCVCubeDetector
from camera_io import load_hsv_config
hpath = Path(sys.argv[2])
hmap = HomographyMapper.load(hpath); h_raw = json.loads(hpath.read_text())
ctrl = JR.PolicyController(KIT)
alpha, resid, n = JR.estimate_board_alignment(h_raw); ctrl.set_board_alignment(alpha)
if "goal_center_robot_xy" in h_raw: ctrl.goal_center[:2] = ctrl.to_virtual_xy(np.array(h_raw["goal_center_robot_xy"]))
hsv, min_area = load_hsv_config(KIT / "config/hsv_default.yaml")
det = OpenCVCubeDetector(hmap, plane_z=0.0, hsv_ranges=hsv, min_area_px=min_area, workspace_xy=((0.18, 0.46), (-0.16, 0.16)))
g = ctrl.goal_center[:2]
print(f"goal (policy) ({g[0]*1e3:.1f}, {g[1]*1e3:+.1f}) mm, align {np.degrees(alpha):+.2f} deg")
for cp in sys.argv[3:]:
    rows = list(csv.DictReader(open(cp)))
    cap = cv2.VideoCapture(str(Path(cp).with_suffix(".mp4"))); frames = []
    while True:
        ok, f = cap.read()
        if not ok: break
        frames.append(f)
    pol = [i for i, r in enumerate(rows) if r["phase"] == "policy"]
    est = (float(rows[pol[-1]]["cube_x_mm"]), float(rows[pol[-1]]["cube_y_mm"]))
    ret = [i for i, r in enumerate(rows) if r["phase"] == "return"]
    tail = ret[-15:] if ret else list(range(len(rows) - 15, len(rows)))
    xs = []
    for i in tail:
        if i < len(frames):
            d = det.detect(cv2.cvtColor(frames[i], cv2.COLOR_BGR2RGB))
            if d.valid: xs.append(ctrl.to_virtual_xy(d.xy_m))
    name = Path(cp).stem
    if not xs:
        print(f"{name}: 프레임 {len(frames)} / CSV {len(rows)} | 마지막 프레임에서 큐브 못 찾음 | 러너 추정 ({est[0]:.1f}, {est[1]:+.1f})"); continue
    t = np.median(np.array(xs), axis=0) * 1e3
    print(f"{name}: 프레임 {len(frames)} / CSV {len(rows)} | 실제 최종 ({t[0]:.1f}, {t[1]:+.1f}) mm  러너 추정 ({est[0]:.1f}, {est[1]:+.1f})  "
          f"차이 ({t[0]-est[0]:+.1f}, {t[1]-est[1]:+.1f}) | 목표 중심과 ({t[0]-g[0]*1e3:+.1f}, {t[1]-g[1]*1e3:+.1f}) mm")
