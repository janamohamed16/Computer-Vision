"""Sports Court Line Detector & Top-Down Tactical View (Project 6).

Pipeline: white-line colour segmentation -> Canny -> HoughLinesP -> split
segments into the two court directions -> outermost lines = court boundary
-> intersect for 4 corners -> match to the court template (longer side =
court length) -> homography -> warp to a top-down tactical diagram.
Stretch goal: project player/ball positions (pixel clicks) onto the diagram.

Usage:
    python court.py frame.jpg --sport basketball -o outputs/
    python court.py frame.jpg --points "412,530;700,610" -o outputs/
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

from cvcommon.geometry import order_points, quad_from_lines
from cvcommon.io import imread, imwrite


@dataclass(frozen=True)
class CourtSpec:
    name: str
    length: float      # metres (x on the diagram)
    width: float       # metres (y on the diagram)


COURTS = {"basketball": CourtSpec("basketball", 28.0, 15.0),
          "futsal": CourtSpec("futsal", 40.0, 20.0)}


def draw_template(spec: CourtSpec, ppm: int = 25, margin_m: float = 1.5,
                  floor=(110, 160, 205), line=(255, 255, 255), thickness: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Top-down court diagram. Returns (image, court-corner pixel coords TL TR BR BL)."""
    L, Wd = spec.length, spec.width
    W = int((L + 2 * margin_m) * ppm)
    H = int((Wd + 2 * margin_m) * ppm)
    img = np.full((H, W, 3), floor, np.uint8)

    def P(x, y):  # metres -> pixels
        return int(round((x + margin_m) * ppm)), int(round((y + margin_m) * ppm))

    def circle(cx, cy, r, a0=0, a1=360):
        cv2.ellipse(img, P(cx, cy), (int(r * ppm), int(r * ppm)), 0, a0, a1, line, thickness, cv2.LINE_AA)

    cv2.rectangle(img, P(0, 0), P(L, Wd), line, thickness)
    cv2.line(img, P(L / 2, 0), P(L / 2, Wd), line, thickness)
    if spec.name == "basketball":
        circle(L / 2, Wd / 2, 1.8)
        for side in (0, 1):
            x0 = 0 if side == 0 else L
            s = 1 if side == 0 else -1
            # key (restricted area) 5.8 m deep, 4.9 m wide
            cv2.rectangle(img, P(x0, Wd / 2 - 2.45), P(x0 + s * 5.8, Wd / 2 + 2.45), line, thickness)
            circle(x0 + s * 5.8, Wd / 2, 1.8)
            # three-point line: straight 0.9 m from the sideline, arc r=6.75 m from the basket
            bx = x0 + s * 1.575
            y_c = 6.6  # half-width where the arc meets the straight part
            xs = bx + s * np.sqrt(6.75 ** 2 - y_c ** 2)
            cv2.line(img, P(x0, Wd / 2 - y_c), P(xs, Wd / 2 - y_c), line, thickness)
            cv2.line(img, P(x0, Wd / 2 + y_c), P(xs, Wd / 2 + y_c), line, thickness)
            ang = np.degrees(np.arcsin(y_c / 6.75))
            if side == 0:
                circle(bx, Wd / 2, 6.75, -ang, ang)
            else:
                circle(bx, Wd / 2, 6.75, 180 - ang, 180 + ang)
    else:  # futsal: centre circle r=3 m, penalty areas as quarter circles r=6 m
        circle(L / 2, Wd / 2, 3.0)
        for side in (0, 1):
            x0 = 0 if side == 0 else L
            s = 1 if side == 0 else -1
            if side == 0:
                circle(0, Wd / 2 - 1.58, 6, -90, 0); circle(0, Wd / 2 + 1.58, 6, 0, 90)
            else:
                circle(L, Wd / 2 - 1.58, 6, 180, 270); circle(L, Wd / 2 + 1.58, 6, 90, 180)
            cv2.line(img, P(x0 + s * 6, Wd / 2 - 1.58), P(x0 + s * 6, Wd / 2 + 1.58), line, thickness)
    corners = np.array([P(0, 0), P(L, 0), P(L, Wd), P(0, Wd)], np.float32)
    return img, corners


def line_mask(img: np.ndarray) -> np.ndarray:
    """White/bright, low-saturation paint, thinned to its centreline."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2].astype(np.int16)
    # "brighter than the local floor" makes it robust to uneven lighting
    local = cv2.blur(v, (31, 31))
    m = ((hsv[:, :, 1] < 70) & (v > local + 25) & (v > 150)).astype(np.uint8) * 255
    # remove isolated speckle but keep thin, distant lines (1-2 px wide)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= 30
    return (keep[lab] * 255).astype(np.uint8)


def detect_segments(img: np.ndarray) -> np.ndarray:
    m = line_mask(img)
    h, w = m.shape
    segs = cv2.HoughLinesP(m, 1, np.pi / 360, threshold=60,
                           minLineLength=int(0.08 * w), maxLineGap=int(0.02 * w))
    return np.empty((0, 4)) if segs is None else segs.reshape(-1, 4).astype(np.float32)


def court_corners(img: np.ndarray) -> np.ndarray:
    """4 outer court corners in the image, ordered TL TR BR BL."""
    segs = detect_segments(img)
    quad = quad_from_lines(segs)
    if quad is None or cv2.contourArea(quad) < 0.05 * img.shape[0] * img.shape[1]:
        raise RuntimeError("could not find the court boundary lines; pass --corners")
    return quad


def homography_to_template(corners: np.ndarray, tmpl_corners: np.ndarray) -> np.ndarray:
    """Match image corners to the template, putting the court's length along x.

    Of the two cyclic assignments that keep orientation, pick the one whose
    long image sides map to the long template sides (the camera usually sees
    the length of the court along the image's horizontal).
    """
    c = order_points(corners)
    top = np.linalg.norm(c[1] - c[0]) + np.linalg.norm(c[2] - c[3])
    side = np.linalg.norm(c[3] - c[0]) + np.linalg.norm(c[2] - c[1])
    # perspective foreshortens the far side; correct the comparison roughly
    if top >= side * 0.6:
        src = c
    else:
        src = np.roll(c, -1, axis=0)
    return cv2.getPerspectiveTransform(src.astype(np.float32), tmpl_corners.astype(np.float32))


def project_points(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return cv2.perspectiveTransform(np.asarray(pts, np.float32).reshape(-1, 1, 2), H).reshape(-1, 2)


def pixels_to_metres(p_px: np.ndarray, ppm: int = 25, margin_m: float = 1.5) -> np.ndarray:
    return np.asarray(p_px) / ppm - margin_m


@dataclass
class TopDownResult:
    corners: np.ndarray
    H: np.ndarray
    topdown: np.ndarray       # warped camera image
    diagram: np.ndarray       # clean tactical diagram with projected points
    points_m: np.ndarray      # projected points in court metres


def to_topdown(img: np.ndarray, sport: str = "basketball", points: np.ndarray | None = None,
               corners: np.ndarray | None = None) -> TopDownResult:
    spec = COURTS[sport]
    tmpl, tc = draw_template(spec)
    corners = court_corners(img) if corners is None else order_points(corners)
    H = homography_to_template(corners, tc)
    warped = cv2.warpPerspective(img, H, (tmpl.shape[1], tmpl.shape[0]))
    diagram = tmpl.copy()
    pts_m = np.empty((0, 2))
    if points is not None and len(points):
        pp = project_points(H, points)
        pts_m = pixels_to_metres(pp)
        for k, (x, y) in enumerate(pp):
            cv2.circle(diagram, (int(x), int(y)), 9, (0, 0, 220), -1, cv2.LINE_AA)
            cv2.putText(diagram, str(k + 1), (int(x) - 5, int(y) + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (255, 255, 255), 1, cv2.LINE_AA)
    return TopDownResult(corners, H, warped, diagram, pts_m)


def draw_detection(img: np.ndarray, res: TopDownResult, sport: str) -> np.ndarray:
    """Back-project the template lines onto the photo to visualise the fit."""
    tmpl, _ = draw_template(COURTS[sport], floor=(0, 0, 0), line=(255, 255, 255))
    Hinv = np.linalg.inv(res.H)
    back = cv2.warpPerspective(tmpl, Hinv, (img.shape[1], img.shape[0]))
    out = img.copy()
    out[back[:, :, 0] > 128] = (0, 0, 255)
    for p in res.corners.astype(int):
        cv2.circle(out, tuple(p), 7, (0, 255, 0), -1)
    return out


def parse_points(s: str | None) -> np.ndarray | None:
    if not s:
        return None
    return np.array([[float(v) for v in p.split(",")] for p in s.split(";") if p], np.float32)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image")
    ap.add_argument("--sport", choices=list(COURTS), default="basketball")
    ap.add_argument("--points", help="player/ball pixels 'x,y;x,y' to project")
    ap.add_argument("--corners", help="manual court corners 'x,y;x,y;x,y;x,y' (skip detection)")
    ap.add_argument("-o", "--out", default="outputs")
    a = ap.parse_args(argv)
    img = imread(a.image)
    res = to_topdown(img, a.sport, parse_points(a.points), parse_points(a.corners))
    out = Path(a.out)
    stem = Path(a.image).stem
    imwrite(out / f"{stem}_fit.jpg", draw_detection(img, res, a.sport))
    imwrite(out / f"{stem}_topdown.jpg", res.topdown)
    imwrite(out / f"{stem}_diagram.png", res.diagram)
    print("court corners (px):", np.round(res.corners, 1).tolist())
    for k, (x, y) in enumerate(res.points_m):
        print(f"point {k + 1}: ({x:.2f} m, {y:.2f} m) on the court")
    (out / f"{stem}_homography.json").write_text(json.dumps({"H": res.H.tolist()}))


if __name__ == "__main__":
    main()
