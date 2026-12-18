"""Render a court as seen from the stands, with known corners and players."""
from __future__ import annotations

import cv2
import numpy as np

from court import COURTS, draw_template


def stands_view(sport: str = "basketball", seed: int = 0, size=(1280, 720)):
    """Returns (image, true court corners TL TR BR BL, players px, players metres)."""
    rng = np.random.default_rng(seed)
    tmpl, tc = draw_template(COURTS[sport], ppm=40, thickness=3)
    W, H = size
    # far sideline is short and high, near sideline long and low (broadcast camera)
    dst = np.array([[0.22 * W, 0.30 * H], [0.78 * W, 0.30 * H], [0.97 * W, 0.86 * H], [0.03 * W, 0.86 * H]])
    dst = (dst + rng.uniform(-20, 20, dst.shape)).astype(np.float32)
    M = cv2.getPerspectiveTransform(tc, dst)
    # surrounding floor: extend the template with apron so lines don't touch image edges
    bg = np.zeros((H, W, 3), np.uint8)
    bg[: int(0.22 * H)] = (60, 50, 45)                     # crowd / stands
    crowd = rng.integers(0, 255, (int(0.22 * H) // 6, W // 6, 3)).astype(np.uint8)
    bg[: crowd.shape[0] * 6] = cv2.resize(crowd, (W, crowd.shape[0] * 6), interpolation=cv2.INTER_NEAREST) // 2
    bg[int(0.22 * H):] = (95, 140, 180)                     # floor apron
    img = cv2.warpPerspective(tmpl, M, (W, H), dst=bg, borderMode=cv2.BORDER_TRANSPARENT)
    # a few players (dark blobs) standing on the court
    spec = COURTS[sport]
    players_m = np.column_stack([rng.uniform(2, spec.length - 2, 5), rng.uniform(2, spec.width - 2, 5)])
    players_tmpl = (players_m + 1.5) * 40
    feet = cv2.perspectiveTransform(players_tmpl.reshape(-1, 1, 2).astype(np.float32), M).reshape(-1, 2)
    for x, y in feet:
        h = int(0.09 * H * (y / H + 0.3))
        cv2.rectangle(img, (int(x - h * 0.18), int(y - h)), (int(x + h * 0.18), int(y)), (30, 30, 150), -1)
        cv2.circle(img, (int(x), int(y - h - h * 0.12)), int(h * 0.12), (60, 90, 140), -1)
    img = np.clip(img.astype(np.float32) * np.linspace(0.85, 1.05, W)[None, :, None]
                  + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)
    corners = cv2.perspectiveTransform(tc.reshape(-1, 1, 2), M).reshape(-1, 2)
    return cv2.GaussianBlur(img, (3, 3), 0), corners, feet, players_m
