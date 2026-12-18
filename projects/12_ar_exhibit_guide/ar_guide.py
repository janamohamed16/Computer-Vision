"""AR Museum & Campus Exhibit Guide (Project 12).

Pipeline: one-time camera calibration -> detect printed ArUco markers ->
solvePnP (IPPE_SQUARE) for each marker's 6-DoF pose -> project a virtual
info card that floats above the marker, warp the rendered card into the
frame, anchored to the marker. Multiple markers each trigger their own
content (stretch goal), defined in a JSON file.

Usage:
    python ar_guide.py markers --ids 0 1 2 --mm 80 -o printable/   # print these
    python ar_guide.py run video.mp4 --content content.json --marker-mm 80 \
        [--camera camera.json] -o outputs/ar.mp4
    python ar_guide.py run 0 ...          # webcam (needs a GUI build of OpenCV)
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # this folder, for cvcommon/

import cv2
import numpy as np

from cvcommon.calib import Intrinsics, detect_markers, marker_image, marker_object_points
from cvcommon.io import VideoWriter, imread, imwrite, read_frames, video_fps

DEFAULT_CONTENT = {
    "0": {"title": "Main Library", "body": ["Opened 1996", "Open 8:00 - 20:00", "Floor 2: Arabic manuscripts"],
          "color": [180, 90, 20]},
    "1": {"title": "Computer Vision Lab", "body": ["CSE381 / CSE5635", "Room C-204", "Demo day: Week 15"],
          "color": [40, 140, 40]},
    "2": {"title": "Pharaonic Statue (replica)", "body": ["Granite, New Kingdom style", "Height 2.1 m",
                                                          "Scan for audio guide"], "color": [30, 60, 170]},
}


@dataclass
class Pose:
    marker_id: int
    rvec: np.ndarray
    tvec: np.ndarray
    reproj_error: float

    @property
    def distance(self) -> float:
        return float(np.linalg.norm(self.tvec))


def estimate_poses(frame: np.ndarray, intr: Intrinsics, marker_size: float) -> list[Pose]:
    obj = marker_object_points(marker_size)
    poses = []
    for mid, corners in detect_markers(frame).items():
        ok, rvec, tvec = cv2.solvePnP(obj, corners.astype(np.float32), intr.K, intr.dist,
                                      flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not ok:
            continue
        proj, _ = cv2.projectPoints(obj, rvec, tvec, intr.K, intr.dist)
        err = float(np.linalg.norm(proj.reshape(-1, 2) - corners, axis=1).mean())
        poses.append(Pose(mid, rvec, tvec, err))
    return poses


def render_card(content: dict, w: int = 600, h: int = 360) -> np.ndarray:
    col = tuple(int(c) for c in content.get("color", (120, 60, 20)))
    card = np.full((h, w, 3), 250, np.uint8)
    cv2.rectangle(card, (0, 0), (w, 80), col, -1)
    cv2.putText(card, content["title"], (20, 55), cv2.FONT_HERSHEY_DUPLEX, 1.1, (255, 255, 255), 2, cv2.LINE_AA)
    for k, line in enumerate(content.get("body", [])):
        cv2.putText(card, line, (24, 140 + 60 * k), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (40, 40, 40), 2, cv2.LINE_AA)
    cv2.rectangle(card, (0, 0), (w - 1, h - 1), col, 6)
    return card


def card_corners_3d(marker_size: float, aspect: float = 0.6, scale: float = 3.0,
                    lift: float = 0.6) -> np.ndarray:
    """Card in the marker's plane, sitting above the marker (marker y is up).

    Width = ``scale`` x marker size; ``lift`` = gap above the marker top, in
    marker sizes; slight tilt toward the viewer (z) so it reads as floating.
    """
    W = scale * marker_size
    H = W * aspect
    y0 = marker_size / 2 + lift * marker_size
    tilt = 0.25 * H
    return np.array([[-W / 2, y0 + H, tilt], [W / 2, y0 + H, tilt],
                     [W / 2, y0, 0], [-W / 2, y0, 0]], np.float32)     # TL TR BR BL


def overlay_card(frame: np.ndarray, card: np.ndarray, pose: Pose, intr: Intrinsics,
                 marker_size: float, alpha: float = 0.92) -> np.ndarray:
    pts3 = card_corners_3d(marker_size, card.shape[0] / card.shape[1])
    pts2, _ = cv2.projectPoints(pts3, pose.rvec, pose.tvec, intr.K, intr.dist)
    pts2 = pts2.reshape(-1, 2).astype(np.float32)
    h, w = card.shape[:2]
    src = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    H = cv2.getPerspectiveTransform(src, pts2)
    warped = cv2.warpPerspective(card, H, (frame.shape[1], frame.shape[0]))
    mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), H, (frame.shape[1], frame.shape[0]))
    m = (mask.astype(np.float32) / 255 * alpha)[..., None]
    out = (frame.astype(np.float32) * (1 - m) + warped.astype(np.float32) * m).astype(np.uint8)
    # a "string" from the marker to the card
    anchor = cv2.projectPoints(np.array([[0, marker_size / 2, 0]], np.float32), pose.rvec, pose.tvec,
                               intr.K, intr.dist)[0].reshape(2)
    bottom = (pts2[2] + pts2[3]) / 2
    cv2.line(out, tuple(anchor.astype(int)), tuple(bottom.astype(int)), (255, 255, 255), 2, cv2.LINE_AA)
    return out


def annotate(frame: np.ndarray, intr: Intrinsics, marker_size: float, content: dict,
             draw_axes: bool = True) -> tuple[np.ndarray, list[Pose]]:
    poses = estimate_poses(frame, intr, marker_size)
    out = frame.copy()
    # draw far cards first so near ones end up on top
    for p in sorted(poses, key=lambda p: -p.distance):
        c = content.get(str(p.marker_id))
        if draw_axes:
            cv2.drawFrameAxes(out, intr.K, intr.dist, p.rvec, p.tvec, marker_size * 0.5, 2)
        if c is not None:
            out = overlay_card(out, render_card(c), p, intr, marker_size)
    return out, poses


def make_printable(ids: list[int], mm: float, out_dir: Path, dpi: int = 300) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    px = int(mm / 25.4 * dpi)
    for i in ids:
        img = marker_image(i, px, border_px=px // 4)
        cv2.putText(img, f"id {i}  {mm:g} mm", (10, img.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, 0, 2)
        imwrite(out_dir / f"marker_{i}.png", img)
    print(f"{len(ids)} markers -> {out_dir} (print at {dpi} dpi, 100% scale; measure the black square)")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("markers")
    m.add_argument("--ids", type=int, nargs="+", default=[0, 1, 2])
    m.add_argument("--mm", type=float, default=80)
    m.add_argument("-o", "--out", default="printable")
    r = sub.add_parser("run")
    r.add_argument("source", help="video file, image, or webcam index")
    r.add_argument("--content", help="JSON {marker_id: {title, body[], color}}")
    r.add_argument("--marker-mm", type=float, default=80)
    r.add_argument("--camera", help="camera.json from calibration (else a 65 deg FOV guess)")
    r.add_argument("-o", "--out", default="outputs/ar.mp4")
    a = ap.parse_args(argv)
    if a.cmd == "markers":
        make_printable(a.ids, a.mm, Path(a.out))
        return
    content = json.loads(Path(a.content).read_text()) if a.content else DEFAULT_CONTENT
    src = int(a.source) if a.source.isdigit() else a.source
    if isinstance(src, str) and Path(src).suffix.lower() in {".jpg", ".jpeg", ".png"}:
        frame = imread(src)
        intr = Intrinsics.load(a.camera) if a.camera else Intrinsics.guess(frame.shape[1], frame.shape[0])
        out, poses = annotate(frame, intr, a.marker_mm, content)
        imwrite(Path(a.out).with_suffix(".jpg"), out)
        for p in poses:
            print(f"marker {p.marker_id}: distance {p.distance:.0f} mm, reprojection {p.reproj_error:.2f}px")
        return
    intr = None
    with VideoWriter(a.out, video_fps(src) if isinstance(src, str) else 30) as w:
        for frame in read_frames(src):
            if intr is None:
                intr = Intrinsics.load(a.camera) if a.camera else Intrinsics.guess(frame.shape[1], frame.shape[0])
            out, _ = annotate(frame, intr, a.marker_mm, content)
            w.write(out)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
