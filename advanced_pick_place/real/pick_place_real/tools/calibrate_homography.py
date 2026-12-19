#!/usr/bin/env python3
"""작업판 체커 꼭짓점을 클릭해서 픽셀 → base_link Homography를 만든다.

  python3 calibrate_homography.py --image ~/pick/calib/snapshot.png --output ~/pick/calib/homography.yaml

체커 한 칸 = 60 mm, 빨간 인쇄 기준점 = (0.270, 0.000). 꼭짓점 좌표는 x = 0.27 + 0.06*i, y = 0.06*j.
화면에 표시되는 순서대로 해당 꼭짓점을 클릭한다. (탑뷰 그림 기준 위쪽 = +X, 왼쪽 = +Y)
잘못 클릭하면 'u' 로 취소, 모두 찍으면 자동 계산, 'q' 로 중단.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml

# 기본 보정점 12개: x 4줄 x y 3줄 (시작영역·목표영역을 둘러쌈)
DEFAULT_POINTS = [(round(0.21 + 0.06 * i, 3), round(0.06 * j, 3)) for i in range(4) for j in (1, 0, -1)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    image = cv2.imread(str(Path(args.image).expanduser()))
    if image is None:
        raise SystemExit(f"이미지를 열 수 없습니다: {args.image}")
    clicks: list[tuple[float, float]] = []

    def on_mouse(event, u, v, *_):
        if event == cv2.EVENT_LBUTTONDOWN and len(clicks) < len(DEFAULT_POINTS):
            clicks.append((float(u), float(v)))

    cv2.namedWindow("calib")
    cv2.setMouseCallback("calib", on_mouse)
    while len(clicks) < len(DEFAULT_POINTS):
        view = image.copy()
        for k, (u, v) in enumerate(clicks):
            cv2.circle(view, (int(u), int(v)), 4, (0, 0, 255), -1)
            cv2.putText(view, str(DEFAULT_POINTS[k]), (int(u) + 5, int(v) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
        nxt = DEFAULT_POINTS[len(clicks)]
        cv2.putText(view, f"click base ({nxt[0]:.2f}, {nxt[1]:+.2f})  [{len(clicks)+1}/{len(DEFAULT_POINTS)}]  u=undo q=quit",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.imshow("calib", view)
        key = cv2.waitKey(30) & 0xFF
        if key == ord("u") and clicks:
            clicks.pop()
        elif key == ord("q"):
            raise SystemExit("중단")
    cv2.destroyAllWindows()

    src = np.array(clicks, dtype=np.float64)
    dst = np.array(DEFAULT_POINTS, dtype=np.float64)
    H, _ = cv2.findHomography(src, dst, 0)
    proj = cv2.perspectiveTransform(src[None], H)[0]
    err_mm = np.linalg.norm(proj - dst, axis=1) * 1000
    print(f"재투영 오차: 평균 {err_mm.mean():.2f} mm, 최대 {err_mm.max():.2f} mm  (2 mm 이하 권장)")

    out = Path(args.output).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump({
        "homography": H.tolist(),
        "pixels": src.tolist(), "base_xy": dst.tolist(),
        "mean_error_mm": float(err_mm.mean()),
    }), encoding="utf-8")
    print(f"저장: {out}")


if __name__ == "__main__":
    main()
