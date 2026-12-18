"""Photogrammetric Fruit & Produce Sizer (Project 8).

Pipeline: (optional) undistort with calibrated intrinsics -> find the
reference ArUco marker lying on the table -> plane homography to millimetres
-> rectify to a metric top-down view -> segment produce (Otsu on saturation,
refined with GrabCut) -> per-item length / width / area / equivalent diameter
-> colour-based ripeness grade (stretch goal).

Usage:
    python -m cvcommon.calib  # or: python sizer.py calibrate "calib/*.jpg"
    python sizer.py measure photo.jpg --marker-mm 50 [--camera camera.json] -o outputs/
"""
from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # this folder, for cvcommon/

import cv2
import numpy as np

from cvcommon.calib import Intrinsics, calibrate_cli, detect_markers, plane_homography_from_marker
from cvcommon.io import imread, imwrite, put_label

PX_PER_MM = 4.0   # resolution of the rectified metric view


@dataclass
class Item:
    id: int
    length_mm: float          # major axis of the fitted ellipse
    width_mm: float           # minor axis
    area_mm2: float
    equiv_diameter_mm: float
    hue: float                # mean OpenCV hue (0-180)
    grade: str
    cx_mm: float
    cy_mm: float


# Ripeness stages by mean hue (OpenCV 0-180 scale). Tomato-style scale
# (USDA colour classes, simplified); edit for dates, mangoes, etc.
RIPENESS = [(0, 10, "red (ripe)"), (10, 18, "light red / pink"), (18, 28, "turning"),
            (28, 40, "breaker"), (40, 95, "green (unripe)"), (160, 181, "red (ripe)")]


def ripeness(hue: float) -> str:
    for lo, hi, name in RIPENESS:
        if lo <= hue < hi:
            return name
    return "unknown"


def metric_view(img: np.ndarray, marker_mm: float, intr: Intrinsics | None = None,
                margin_mm: float = 400) -> tuple[np.ndarray, np.ndarray, int]:
    """Warp the table plane to a top-down view at PX_PER_MM.

    Returns (view, H image->view, marker id). The view covers the whole photo
    footprint on the plane, clipped to +-margin_mm around the marker.
    """
    if intr is not None:
        img = cv2.undistort(img, intr.K, intr.dist)
    markers = detect_markers(img)
    if not markers:
        raise RuntimeError("reference marker not found in the photo")
    mid, corners = next(iter(markers.items()))
    H_mm = plane_homography_from_marker(corners, marker_mm)
    h, w = img.shape[:2]
    foot = cv2.perspectiveTransform(np.array([[[0, 0]], [[w, 0]], [[w, h]], [[0, h]]], np.float32), H_mm)
    foot = foot.reshape(-1, 2).clip(-margin_mm, margin_mm + marker_mm)
    x0, y0 = foot.min(0)
    x1, y1 = foot.max(0)
    S = np.array([[PX_PER_MM, 0, -x0 * PX_PER_MM], [0, PX_PER_MM, -y0 * PX_PER_MM], [0, 0, 1]])
    H = S @ H_mm
    size = (int((x1 - x0) * PX_PER_MM), int((y1 - y0) * PX_PER_MM))
    view = cv2.warpPerspective(img, H, size, flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    return view, H, mid


def segment(view: np.ndarray, marker_poly: np.ndarray | None = None, grabcut: bool = True) -> np.ndarray:
    """Binary mask of produce: saturated blobs on a pale background."""
    hsv = cv2.cvtColor(view, cv2.COLOR_BGR2HSV)
    sat = cv2.GaussianBlur(hsv[:, :, 1], (5, 5), 0)
    valid = (view.max(2) > 0).astype(np.uint8)
    _, m = cv2.threshold(sat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m &= valid * 255
    if marker_poly is not None:
        cv2.fillPoly(m, [marker_poly.astype(np.int32)], 0)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    # drop blobs touching the edge of the photographed area: that is whatever
    # lies beyond the table/paper, not produce placed on it
    inner = cv2.erode(valid, np.ones((7, 7), np.uint8))
    inner[:3, :] = 0; inner[-3:, :] = 0; inner[:, :3] = 0; inner[:, -3:] = 0
    n, lab, _, _ = cv2.connectedComponentsWithStats(m)
    touching = np.unique(lab[(m > 0) & (inner == 0)])
    m[np.isin(lab, touching[touching > 0])] = 0
    if grabcut and m.any():
        gc = np.where(m > 0, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
        gc[cv2.erode(m, np.ones((15, 15), np.uint8)) > 0] = cv2.GC_FGD
        gc[cv2.dilate(m, np.ones((25, 25), np.uint8)) == 0] = cv2.GC_BGD
        gc[valid == 0] = cv2.GC_BGD
        bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(view, gc, None, bgd, fgd, 3, cv2.GC_INIT_WITH_MASK)
            m = np.where((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        except cv2.error:
            pass
    return m


def measure(view: np.ndarray, mask: np.ndarray, min_area_mm2: float = 50) -> list[Item]:
    hsv = cv2.cvtColor(view, cv2.COLOR_BGR2HSV)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    items = []
    for c in contours:
        area = cv2.contourArea(c) / PX_PER_MM ** 2
        if area < min_area_mm2 or len(c) < 5:
            continue
        (cx, cy), (a, b), _ = cv2.fitEllipse(c)
        m = np.zeros(mask.shape, np.uint8)
        cv2.drawContours(m, [c], -1, 255, -1)
        m = cv2.erode(m, np.ones((7, 7), np.uint8))   # avoid edge pixels for colour
        hues = hsv[:, :, 0][m > 0].astype(np.float32)
        # circular mean, since red wraps around 0/180
        ang = hues / 180 * 2 * np.pi
        hue = (np.degrees(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())) / 2) % 180
        items.append(Item(len(items) + 1, max(a, b) / PX_PER_MM, min(a, b) / PX_PER_MM, area,
                          2 * np.sqrt(area / np.pi), float(hue), ripeness(float(hue)),
                          cx / PX_PER_MM, cy / PX_PER_MM))
    return items


def run(img: np.ndarray, marker_mm: float, intr: Intrinsics | None = None
        ) -> tuple[list[Item], np.ndarray, np.ndarray]:
    view, H, mid = metric_view(img, marker_mm, intr)
    # marker footprint in the view (to exclude it from segmentation)
    src = img if intr is None else cv2.undistort(img, intr.K, intr.dist)
    poly = cv2.perspectiveTransform(detect_markers(src)[mid].reshape(-1, 1, 2), H).reshape(-1, 2)
    centre = poly.mean(0)
    poly = centre + 1.3 * (poly - centre)       # include the white border
    mask = segment(view, poly)
    return measure(view, mask), view, mask


def annotate(view: np.ndarray, mask: np.ndarray, items: list[Item]) -> np.ndarray:
    out = view.copy()
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, (0, 255, 0), 2)
    for it in items:
        x, y = int(it.cx_mm * PX_PER_MM), int(it.cy_mm * PX_PER_MM)
        put_label(out, f"#{it.id} {it.length_mm:.0f}x{it.width_mm:.0f}mm", (x - 50, y), 0.5)
        put_label(out, it.grade, (x - 50, y + 20), 0.45)
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calibrate", help="chessboard calibration -> camera.json")
    c.add_argument("rest", nargs=argparse.REMAINDER)
    m = sub.add_parser("measure")
    m.add_argument("image")
    m.add_argument("--marker-mm", type=float, required=True, help="printed ArUco (4x4_50) side length")
    m.add_argument("--camera", help="camera.json from calibration (undistorts first)")
    m.add_argument("-o", "--out", default="outputs")
    a = ap.parse_args(argv)
    if a.cmd == "calibrate":
        calibrate_cli(a.rest)
        return
    intr = Intrinsics.load(a.camera) if a.camera else None
    items, view, mask = run(imread(a.image), a.marker_mm, intr)
    out = Path(a.out)
    imwrite(out / f"{Path(a.image).stem}_measured.jpg", annotate(view, mask, items))
    with open(out / f"{Path(a.image).stem}_items.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(asdict(items[0]).keys()) if items else ["id"])
        w.writeheader()
        for it in items:
            w.writerow({k: round(v, 2) if isinstance(v, float) else v for k, v in asdict(it).items()})
    for it in items:
        print(f"#{it.id}: {it.length_mm:.1f} x {it.width_mm:.1f} mm, equiv. diameter "
              f"{it.equiv_diameter_mm:.1f} mm, {it.grade}")


if __name__ == "__main__":
    main()
