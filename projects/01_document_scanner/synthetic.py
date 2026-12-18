"""Synthetic "phone photo of a page" generator with ground-truth corners.

Lets the pipeline be tested and demoed before any real photos are captured.
"""
from __future__ import annotations

import cv2
import numpy as np


def make_page(w: int = 620, h: int = 877, rng: np.random.Generator | None = None) -> np.ndarray:
    rng = rng or np.random.default_rng(0)
    page = np.full((h, w, 3), 245, np.uint8)
    cv2.putText(page, "CSE381 Computer Vision", (40, 80), cv2.FONT_HERSHEY_DUPLEX, 1.1, (20, 20, 20), 2)
    y = 140
    while y < h - 60:
        x = 40
        while x < w - 80:
            word = int(rng.integers(30, 110))
            cv2.rectangle(page, (x, y), (min(x + word, w - 40), y + 10), (40, 40, 40), -1)
            x += word + int(rng.integers(10, 20))
        y += int(rng.integers(24, 34))
    return page


def background(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    base = np.array(rng.integers(40, 110, 3), np.uint8)
    bg = np.empty((h, w, 3), np.uint8)
    bg[:] = base
    noise = rng.normal(0, 12, (h // 8, w // 8, 3)).astype(np.float32)
    noise = cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC)
    return np.clip(bg.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def photograph(page: np.ndarray, out_size=(1200, 900), jitter: float = 0.12,
               seed: int = 0, shading: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Project ``page`` into a photo with a random perspective.

    Returns (photo, corners) where corners are TL, TR, BR, BL in the photo.
    """
    rng = np.random.default_rng(seed)
    W, H = out_size
    ph, pw = page.shape[:2]
    scale = 0.7 * min(W / pw, H / ph)
    cx, cy = W / 2, H / 2
    hw, hh = pw * scale / 2, ph * scale / 2
    corners = np.array([[cx - hw, cy - hh], [cx + hw, cy - hh], [cx + hw, cy + hh], [cx - hw, cy + hh]])
    corners += rng.uniform(-jitter, jitter, (4, 2)) * [W * 0.5, H * 0.5] * 0.5
    corners = corners.astype(np.float32)
    src = np.array([[0, 0], [pw, 0], [pw, ph], [0, ph]], np.float32)
    Hm = cv2.getPerspectiveTransform(src, corners)
    bg = background(H, W, rng)
    warped = cv2.warpPerspective(page, Hm, (W, H))
    mask = cv2.warpPerspective(np.full((ph, pw), 255, np.uint8), Hm, (W, H))
    photo = np.where(mask[..., None] > 0, warped, bg)
    if shading:  # uneven lighting gradient, like a desk lamp
        gx = np.linspace(0.75, 1.05, W, dtype=np.float32)[None, :, None]
        gy = np.linspace(1.0, 0.85, H, dtype=np.float32)[:, None, None]
        photo = np.clip(photo.astype(np.float32) * gx * gy, 0, 255).astype(np.uint8)
    photo = cv2.GaussianBlur(photo, (3, 3), 0)
    noise = rng.normal(0, 3, photo.shape)
    photo = np.clip(photo + noise, 0, 255).astype(np.uint8)
    return photo, corners
