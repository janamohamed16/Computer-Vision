"""Render an overhead photo of scattered coins plus an ArUco reference marker."""
from __future__ import annotations

import cv2
import numpy as np

from cvcommon.calib import marker_image

GOLD = (40, 165, 215)     # BGR
SILVER = (185, 185, 180)


def draw_coin(img, c, r, look, rng):
    if look == "bimetal":
        cv2.circle(img, c, r, GOLD, -1, cv2.LINE_AA)
        cv2.circle(img, c, int(r * 0.68), SILVER, -1, cv2.LINE_AA)
    else:
        cv2.circle(img, c, r, GOLD if look == "gold" else SILVER, -1, cv2.LINE_AA)
    # rim + embossing texture
    cv2.circle(img, c, r - 2, (90, 90, 90), 1, cv2.LINE_AA)
    for _ in range(6):
        p = (c[0] + int(rng.integers(-r // 2, r // 2)), c[1] + int(rng.integers(-r // 2, r // 2)))
        cv2.circle(img, p, int(rng.integers(2, max(3, r // 6))), (110, 110, 110), 1, cv2.LINE_AA)


def make_photo(coins: list[tuple[str, float, str]], px_per_mm: float = 8.0, marker_mm: float = 40.0,
               size=(1400, 1000), seed: int = 0) -> tuple[np.ndarray, list[str]]:
    """``coins`` is a list of (name, diameter_mm, look). Returns (image, placed names)."""
    rng = np.random.default_rng(seed)
    W, H = size
    img = np.full((H, W, 3), (60, 95, 45), np.uint8)               # green felt
    img = np.clip(img + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)
    m = marker_image(0, int(marker_mm * px_per_mm), border_px=int(4 * px_per_mm))
    mh = m.shape[0]
    img[20:20 + mh, 20:20 + mh] = cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)
    placed, names = [], []
    for name, d_mm, look in coins:
        r = int(round(d_mm * px_per_mm / 2))
        for _ in range(500):
            c = (int(rng.integers(r + 10, W - r - 10)), int(rng.integers(r + 10, H - r - 10)))
            if c[0] < 20 + mh + r + 10 and c[1] < 20 + mh + r + 10:
                continue
            if all(np.hypot(c[0] - p[0], c[1] - p[1]) > r + pr + 8 for p, pr in placed):
                break
        else:
            continue
        # soft shadow
        cv2.circle(img, (c[0] + 4, c[1] + 5), r, (35, 55, 25), -1, cv2.LINE_AA)
        draw_coin(img, c, r, look, rng)
        placed.append((c, r))
        names.append(name)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    return img, names
