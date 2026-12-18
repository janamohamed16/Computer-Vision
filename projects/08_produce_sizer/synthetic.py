"""Photograph synthetic produce of known size next to an ArUco marker."""
from __future__ import annotations

import cv2
import numpy as np

from cvcommon.calib import marker_image

TOMATO_RED = (35, 40, 200)       # BGR
TURNING = (40, 150, 230)
GREEN = (60, 160, 70)
DATE_BROWN = (30, 60, 120)


def scene(items: list[tuple[float, float, float, float, tuple]], marker_mm: float = 50,
          ppm: float = 6.0, plane_mm=(300, 220), seed: int = 0, out=(1280, 960)):
    """``items``: (cx_mm, cy_mm, length_mm, width_mm, bgr). Returns photo.

    The marker's top-left corner is the plane origin, placed at (20, 20) mm.
    """
    rng = np.random.default_rng(seed)
    PW, PH = int(plane_mm[0] * ppm), int(plane_mm[1] * ppm)
    plane = np.full((PH, PW, 3), (225, 228, 230), np.uint8)
    mk = marker_image(0, int(marker_mm * ppm))
    o = int(20 * ppm)
    plane[o:o + mk.shape[0], o:o + mk.shape[1]] = cv2.cvtColor(mk, cv2.COLOR_GRAY2BGR)
    for cx, cy, L, Wd, col in items:
        c = (int((cx + 20) * ppm), int((cy + 20) * ppm))
        ang = float(rng.uniform(0, 180))
        cv2.ellipse(plane, c, (int(L * ppm / 2), int(Wd * ppm / 2)), ang, 0, 360, col, -1, cv2.LINE_AA)
        # specular highlight + stem (texture for GrabCut)
        cv2.circle(plane, (c[0] - int(L * ppm / 8), c[1] - int(Wd * ppm / 8)), int(Wd * ppm / 10),
                   tuple(min(255, v + 60) for v in col), -1, cv2.LINE_AA)
    W, H = out
    src = np.array([[0, 0], [PW, 0], [PW, PH], [0, PH]], np.float32)
    dst = np.array([[0.12 * W, 0.15 * H], [0.88 * W, 0.10 * H], [0.98 * W, 0.95 * H], [0.02 * W, 0.92 * H]],
                   np.float32)
    dst += rng.uniform(-15, 15, dst.shape).astype(np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    bg = np.full((H, W, 3), (70, 80, 95), np.uint8)
    photo = cv2.warpPerspective(plane, M, (W, H), dst=bg, borderMode=cv2.BORDER_TRANSPARENT)
    photo = np.clip(photo + rng.normal(0, 3, photo.shape), 0, 255).astype(np.uint8)
    return cv2.GaussianBlur(photo, (3, 3), 0)
