"""Planar geometry helpers: corner ordering, quad detection, rectification."""
from __future__ import annotations

import cv2
import numpy as np


def order_points(pts: np.ndarray) -> np.ndarray:
    """Return 4 points ordered top-left, top-right, bottom-right, bottom-left."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()  # y - x
    ordered = np.zeros((4, 2), dtype=np.float32)
    ordered[0] = pts[np.argmin(s)]
    ordered[2] = pts[np.argmax(s)]
    ordered[1] = pts[np.argmin(d)]
    ordered[3] = pts[np.argmax(d)]
    return ordered


def quad_size(quad: np.ndarray) -> tuple[int, int]:
    """Output (width, height) that preserves the longest edges of an ordered quad."""
    tl, tr, br, bl = quad
    w = max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl))
    h = max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl))
    return int(round(w)), int(round(h))


def four_point_warp(image: np.ndarray, quad: np.ndarray,
                    size: tuple[int, int] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Warp the quadrilateral ``quad`` to a fronto-parallel rectangle.

    Returns the warped image and the 3x3 homography (image -> rectified).
    """
    quad = order_points(quad)
    w, h = size if size is not None else quad_size(quad)
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(quad, dst)
    return cv2.warpPerspective(image, H, (w, h), flags=cv2.INTER_CUBIC), H


def largest_quad_contour(edges: np.ndarray, min_area_frac: float = 0.1,
                         eps_frac: float = 0.02) -> np.ndarray | None:
    """Find the largest convex 4-gon in an edge map, or ``None``."""
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    min_area = min_area_frac * edges.shape[0] * edges.shape[1]
    for c in sorted(contours, key=cv2.contourArea, reverse=True)[:10]:
        if cv2.contourArea(c) < min_area:
            break
        approx = cv2.approxPolyDP(c, eps_frac * cv2.arcLength(c, True), True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            return order_points(approx.reshape(4, 2))
    return None


def line_intersection(l1, l2) -> tuple[float, float] | None:
    """Intersect two infinite lines given as (x1, y1, x2, y2)."""
    x1, y1, x2, y2 = map(float, l1)
    x3, y3, x4, y4 = map(float, l2)
    den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(den) < 1e-9:
        return None
    a = x1 * y2 - y1 * x2
    b = x3 * y4 - y3 * x4
    return ((a * (x3 - x4) - (x1 - x2) * b) / den, (a * (y3 - y4) - (y1 - y2) * b) / den)


def split_by_orientation(segments: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split line segments (N, 4) into two dominant orientation groups.

    Uses k-means on the doubled angle so that 0 and 180 degrees coincide.
    Returns (group_a, group_b); group_a is the more horizontal one.
    """
    segs = np.asarray(segments, dtype=np.float32).reshape(-1, 4)
    ang = np.arctan2(segs[:, 3] - segs[:, 1], segs[:, 2] - segs[:, 0])
    feats = np.stack([np.cos(2 * ang), np.sin(2 * ang)], axis=1).astype(np.float32)
    if len(segs) < 2:
        return segs, np.empty((0, 4), np.float32)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4)
    _, labels, centers = cv2.kmeans(feats, 2, None, crit, 5, cv2.KMEANS_PP_CENTERS)
    labels = labels.ravel()
    # centre angle (undo doubling); horizontal-ish group has |cos| large
    c_ang = 0.5 * np.arctan2(centers[:, 1], centers[:, 0])
    horiz = int(np.argmax(np.abs(np.cos(c_ang))))
    return segs[labels == horiz], segs[labels != horiz]


def extreme_lines(segs: np.ndarray, axis: str) -> tuple[np.ndarray, np.ndarray] | None:
    """Pick the two outermost segments of a roughly parallel group.

    ``axis='y'`` for horizontal-ish lines (top/bottom), ``'x'`` for vertical-ish
    (left/right). Each output is a segment refitted from all segments that lie
    close to the extreme one, which makes the result robust to broken lines.
    """
    if len(segs) < 2:
        return None
    idx = 1 if axis == "y" else 0
    mids = (segs[:, idx] + segs[:, idx + 2]) / 2
    lo, hi = np.argmin(mids), np.argmax(mids)
    if lo == hi:
        return None
    span = mids[hi] - mids[lo]
    tol = max(5.0, 0.05 * span)

    def refit(m0):
        sel = segs[np.abs(mids - m0) < tol]
        pts = sel.reshape(-1, 2)
        vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        return np.array([x0 - 1000 * vx, y0 - 1000 * vy, x0 + 1000 * vx, y0 + 1000 * vy])

    return refit(mids[lo]), refit(mids[hi])


def quad_from_lines(segments: np.ndarray) -> np.ndarray | None:
    """Estimate a page/court quadrilateral from Hough segments.

    Groups the segments by orientation, keeps the two outermost lines of each
    group and intersects them.
    """
    if segments is None or len(segments) < 4:
        return None
    horiz, vert = split_by_orientation(segments)
    h = extreme_lines(horiz, "y")
    v = extreme_lines(vert, "x")
    if h is None or v is None:
        return None
    pts = []
    for a in h:
        for b in v:
            p = line_intersection(a, b)
            if p is None:
                return None
            pts.append(p)
    return order_points(np.array(pts, dtype=np.float32))
