"""Render a camera sweep past three exhibit markers and overlay the AR cards."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, for cvcommon

import cv2
import numpy as np

import ar_guide
from cvcommon.calib import Intrinsics
from cvcommon.io import VideoWriter
from synthetic import camera_path, render

OUT = Path(__file__).parent / "outputs"
MARKERS = {0: (-420.0, -150.0), 1: (0.0, -200.0), 2: (420.0, -150.0)}   # mm on the wall
MARKER_MM = 80.0


def main() -> None:
    OUT.mkdir(exist_ok=True)
    intr = Intrinsics.guess(960, 540, fov_deg=70)
    errs = []
    with VideoWriter(OUT / "ar_demo.mp4", 15) as w:
        for k, (rvec, tvec) in enumerate(camera_path(45)):
            frame = render(intr, MARKERS, MARKER_MM, rvec, tvec, seed=k)
            out, poses = ar_guide.annotate(frame, intr, MARKER_MM, ar_guide.DEFAULT_CONTENT)
            w.write(out)
            if k == 22:
                cv2.imwrite(str(OUT / "ar_frame.jpg"), out)
            R, _ = cv2.Rodrigues(rvec)
            for p in poses:
                cx, cy = MARKERS[p.marker_id]
                true_t = R @ np.array([cx, cy, 0.0]) + tvec.ravel()
                errs.append(np.linalg.norm(p.tvec.ravel() - true_t))
    print(f"{len(errs)} marker poses, translation error mean {np.mean(errs):.1f} mm, "
          f"max {np.max(errs):.1f} mm (camera ~1.1 m away)")


if __name__ == "__main__":
    main()
