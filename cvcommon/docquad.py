"""Find a document / card / page quadrilateral in a photo.

Shared by Project 1 (document scanner) and Project 9 (ID & tag rectifier).
Strategy: (1) largest 4-gon from a "bright paper" mask, (2) largest 4-gon from
Canny edges, (3) Hough-line intersections, (4) the full frame.
"""
from __future__ import annotations

import cv2
import numpy as np

from cvcommon.geometry import largest_quad_contour, quad_from_lines
from cvcommon.io import resize_max

WORK_SIDE = 800  # corner search runs on a downscaled copy for speed and stability


def edge_map(gray: np.ndarray) -> np.ndarray:
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    # thresholds relative to the median make Canny robust to exposure
    v = float(np.median(blur))
    edges = cv2.Canny(blur, int(max(0, 0.66 * v)), int(min(255, 1.33 * v)))
    return cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)


def page_mask_edges(img: np.ndarray) -> np.ndarray:
    """Edges of the brightest large blob: helps when the page has busy content."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    # paper: bright and weakly saturated
    score = cv2.subtract(hsv[:, :, 2], hsv[:, :, 1] // 2)
    _, m = cv2.threshold(score, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    return cv2.morphologyEx(m, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))


def find_corners_hough(edges: np.ndarray) -> np.ndarray | None:
    """Stretch goal: page corners as intersections of the 4 dominant edge lines."""
    h, w = edges.shape
    segs = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=80,
                           minLineLength=int(0.25 * min(h, w)), maxLineGap=20)
    if segs is None:
        return None
    quad = quad_from_lines(segs.reshape(-1, 4))
    if quad is None:
        return None
    # reject quads far outside the frame or too small
    if (quad < -0.1 * max(h, w)).any() or (quad[:, 0] > 1.1 * w).any() or (quad[:, 1] > 1.1 * h).any():
        return None
    if cv2.contourArea(quad) < 0.1 * h * w:
        return None
    return quad


def edge_support(edges: np.ndarray, quad: np.ndarray, samples: int = 200) -> float:
    """Fraction of points along the quad's perimeter that lie on an edge pixel."""
    near = cv2.dilate(edges, np.ones((5, 5), np.uint8))
    h, w = near.shape
    hits = total = 0
    for i in range(4):
        a, b = quad[i], quad[(i + 1) % 4]
        for t in np.linspace(0, 1, samples // 4, endpoint=False):
            x, y = (a + t * (b - a)).astype(int)
            total += 1
            hits += 0 <= x < w and 0 <= y < h and near[y, x] > 0
    return hits / max(total, 1)


def find_page_corners(img: np.ndarray, min_support: float = 0.6) -> tuple[np.ndarray, str]:
    """Collect quads from every strategy; keep the largest one that is well
    supported by image edges.

    Taking the largest *supported* quad matters under hard shadows: a shadow
    edge across a card makes the contour methods return only the sunlit part,
    while the Hough lines still find the full card outline.
    """
    small, s = resize_max(img, WORK_SIDE)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    edges = edge_map(gray)
    cands = []
    for e in (page_mask_edges(small), edges):
        q = largest_quad_contour(e, min_area_frac=0.1)
        if q is not None:
            cands.append((q, "contour"))
    q = find_corners_hough(edges)
    if q is not None:
        cands.append((q, "hough"))
    good = [(cv2.contourArea(q), q, m) for q, m in cands if edge_support(edges, q) >= min_support]
    if good:
        _, q, m = max(good, key=lambda g: g[0])
        return q / s, m
    if cands:
        return cands[0][0] / s, cands[0][1]
    h, w = img.shape[:2]
    return np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32), "full-frame"


def refine_corners(img: np.ndarray, corners: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    pts = corners.reshape(-1, 1, 2).astype(np.float32).copy()
    win = max(3, int(0.005 * max(img.shape[:2])))
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
    try:
        refined = cv2.cornerSubPix(gray, pts, (win, win), (-1, -1), crit).reshape(4, 2)
    except cv2.error:
        return corners
    # only accept small moves; cornerSubPix can jump to text near the corner
    ok = np.linalg.norm(refined - corners, axis=1) < 2 * win
    return np.where(ok[:, None], refined, corners).astype(np.float32)
