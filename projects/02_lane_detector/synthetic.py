"""Render simple dashcam-style road clips with known lane geometry.

The camera drifts sideways across the lane so the departure warning fires,
and a ``night`` mode darkens the frame and adds sensor noise and headlight glare.
"""
from __future__ import annotations

import cv2
import numpy as np

W, H = 640, 360
HORIZON = 0.58


def lane_x(y: np.ndarray | float, lane_offset: float, which: int) -> np.ndarray:
    """x position of lane line ``which`` (-1 left, +1 right) at image row y.

    Simple pinhole road model: lines converge to a vanishing point at the
    horizon; ``lane_offset`` (metres, + = car right of centre) shifts them.
    """
    vp_x, vp_y = W / 2, HORIZON * H
    t = (np.asarray(y, dtype=np.float64) - vp_y) / (H - vp_y)  # 0 at horizon, 1 at bottom
    half_lane_px_bottom = 0.42 * W
    x_bottom = W / 2 + which * half_lane_px_bottom - lane_offset * (2 * half_lane_px_bottom / 3.5)
    return vp_x + t * (x_bottom - vp_x)


def render_frame(i: int, lane_offset: float, night: bool, rng: np.random.Generator) -> np.ndarray:
    img = np.zeros((H, W, 3), np.uint8)
    hy = int(HORIZON * H)
    img[:hy] = (40, 30, 20) if night else (200, 170, 120)       # sky
    img[hy:] = (35, 35, 35) if night else (95, 95, 100)         # asphalt
    # asphalt texture
    tex = rng.normal(0, 6, (H - hy, W, 1)).astype(np.float32)
    img[hy:] = np.clip(img[hy:].astype(np.float32) + tex, 0, 255).astype(np.uint8)
    paint = (150, 150, 150) if night else (235, 235, 235)
    yellow = (40, 140, 160) if night else (40, 200, 230)
    ys = np.arange(hy + 2, H)
    for which, col, dashed in ((-1, yellow, False), (1, paint, True)):
        xs = lane_x(ys, lane_offset, which)
        for y, x in zip(ys, xs):
            t = (y - HORIZON * H) / (H - HORIZON * H)
            if dashed and ((y * 1.0 / max(t, 0.05) + i * 25) % 120) > 70:
                continue
            half = max(1, int(6 * t))
            cv2.line(img, (int(x - half), int(y)), (int(x + half), int(y)), col, 1)
    # a car ahead (adds horizontal edges the slope filter must reject)
    cy = int(hy + 40)
    cv2.rectangle(img, (W // 2 - 35, cy - 25), (W // 2 + 35, cy + 5), (30, 30, 120), -1)
    if night:
        cv2.circle(img, (W // 2 - 25, cy), 6, (200, 200, 255), -1)
        cv2.circle(img, (W // 2 + 25, cy), 6, (200, 200, 255), -1)
        img = np.clip(img.astype(np.float32) + rng.normal(0, 10, img.shape), 0, 255).astype(np.uint8)
    return cv2.GaussianBlur(img, (3, 3), 0)


def make_clip(path: str, n: int = 90, night: bool = False, seed: int = 0) -> list[float]:
    """Write an mp4; returns the ground-truth offset (m) per frame."""
    rng = np.random.default_rng(seed)
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 15, (W, H))
    offsets = []
    for i in range(n):
        off = 0.9 * np.sin(2 * np.pi * i / n)   # drift right then left
        offsets.append(off)
        w.write(render_frame(i, off, night, rng))
    w.release()
    return offsets
