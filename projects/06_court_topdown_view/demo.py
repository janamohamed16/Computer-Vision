"""Detect a synthetic basketball court, warp it top-down, project players."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, for cvcommon

import cv2
import numpy as np

import court
from synthetic import stands_view

OUT = Path(__file__).parent / "outputs"


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for sport in ("basketball", "futsal"):
        img, true_corners, feet, players_m = stands_view(sport, seed=2)
        cv2.imwrite(str(OUT / f"{sport}_view.jpg"), img)
        res = court.to_topdown(img, sport, points=feet)
        err_px = np.abs(court.order_points(res.corners) - true_corners).max()
        err_m = np.linalg.norm(res.points_m - players_m, axis=1)
        cv2.imwrite(str(OUT / f"{sport}_fit.jpg"), court.draw_detection(img, res, sport))
        cv2.imwrite(str(OUT / f"{sport}_topdown.jpg"), res.topdown)
        cv2.imwrite(str(OUT / f"{sport}_diagram.png"), res.diagram)
        print(f"{sport}: max corner error {err_px:.1f}px, player position error "
              f"mean {err_m.mean():.2f} m / max {err_m.max():.2f} m")


if __name__ == "__main__":
    main()
