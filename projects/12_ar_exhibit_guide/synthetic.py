"""Render printed markers on a wall from a moving camera with known poses."""
from __future__ import annotations

import cv2
import numpy as np

from cvcommon.calib import Intrinsics, marker_image


def wall_texture(w: int, h: int, rng) -> np.ndarray:
    img = np.full((h, w, 3), (200, 205, 210), np.uint8)
    for y in range(0, h, 40):                                     # bricks
        off = 0 if (y // 40) % 2 == 0 else 40
        for x in range(-off, w, 80):
            cv2.rectangle(img, (x, y), (x + 78, y + 38), tuple(int(v) for v in rng.integers(150, 200, 3)), -1)
    return img


def render(intr: Intrinsics, markers: dict[int, tuple[float, float]], marker_mm: float,
           rvec: np.ndarray, tvec: np.ndarray, seed: int = 0) -> np.ndarray:
    """Markers lie on the wall plane z=0 at the given (x, y) mm centres; y up.

    The wall image is mapped into the camera with the plane-induced homography
    H = K [r1 r2 t] (wall pixels -> camera pixels).
    """
    rng = np.random.default_rng(seed)
    W_mm, H_mm, ppm = 1400.0, 900.0, 1.0
    wall = wall_texture(int(W_mm * ppm), int(H_mm * ppm), rng)
    for mid, (cx, cy) in markers.items():
        side = int(marker_mm * ppm)
        m = marker_image(mid, side, border_px=side // 5)
        s = m.shape[0]
        # wall image coords: x right, y DOWN, origin at wall centre
        u = int((cx + W_mm / 2) * ppm - s / 2)
        v = int((-cy + H_mm / 2) * ppm - s / 2)
        wall[v:v + s, u:u + s] = cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)
    R, _ = cv2.Rodrigues(rvec)
    # wall pixel (u, v) -> wall mm (x, y, 0)
    A = np.array([[1 / ppm, 0, -W_mm / 2], [0, -1 / ppm, H_mm / 2], [0, 0, 1]])
    H = intr.K @ np.column_stack([R[:, 0], R[:, 1], tvec.ravel()]) @ A
    w, h = intr.image_size
    frame = cv2.warpPerspective(wall, H, (w, h), flags=cv2.INTER_LINEAR, borderValue=(60, 60, 60))
    return np.clip(frame + rng.normal(0, 3, frame.shape), 0, 255).astype(np.uint8)


def camera_path(n: int = 60):
    """Camera orbiting slightly in front of the wall. Yields (rvec, tvec)."""
    for k in range(n):
        a = np.radians(-20 + 40 * k / max(n - 1, 1))
        # camera looks at the wall: rotation about y, plus flip so wall y is up in the image
        R_flip = np.diag([1.0, -1.0, -1.0])
        Ry = cv2.Rodrigues(np.array([0, a, 0], np.float64))[0]
        R = Ry @ R_flip
        t = np.array([0.0, 0.0, 1100.0]) + np.array([150 * np.sin(a), 0, 0])
        yield cv2.Rodrigues(R)[0], t.reshape(3, 1)
