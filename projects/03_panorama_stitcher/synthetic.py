"""Make an overlapping photo series from one wide synthetic scene.

Each view is a crop of the scene seen through a slightly rotated camera
(small homography) with its own exposure, like a hand-held phone sweep.
"""
from __future__ import annotations

import cv2
import numpy as np


def scene(w: int = 2400, h: int = 600, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), np.uint8)
    # sky-to-ground gradient
    for y in range(h):
        t = y / h
        img[y] = (int(230 - 120 * t), int(200 - 90 * t), int(150 - 60 * t))
    # "buildings" and texture so every view has features
    for _ in range(140):
        x = int(rng.integers(0, w)); bw = int(rng.integers(30, 160))
        top = int(rng.integers(h // 5, h - 80))
        col = tuple(int(c) for c in rng.integers(40, 220, 3))
        cv2.rectangle(img, (x, top), (x + bw, h), col, -1)
        for wy in range(top + 10, h - 10, 22):
            for wx in range(x + 6, x + bw - 10, 18):
                if rng.random() < 0.7:
                    cv2.rectangle(img, (wx, wy), (wx + 8, wy + 12),
                                  tuple(int(c) for c in rng.integers(0, 255, 3)), -1)
    for _ in range(300):
        c = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        cv2.circle(img, c, int(rng.integers(3, 12)), tuple(int(v) for v in rng.integers(0, 255, 3)), -1)
    return img


def views(img: np.ndarray, n: int = 4, overlap: float = 0.4, seed: int = 0,
          out_h: int = 480) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    H, W = img.shape[:2]
    vw = int(W / (n - (n - 1) * overlap))
    step = int(vw * (1 - overlap))
    out = []
    for k in range(n):
        x0 = min(k * step, W - vw)
        src = np.array([[x0, 0], [x0 + vw, 0], [x0 + vw, H], [x0, H]], np.float32)
        src += rng.uniform(-15, 15, src.shape).astype(np.float32)  # small camera rotation
        dst_w = int(out_h * vw / H)
        dst = np.array([[0, 0], [dst_w, 0], [dst_w, out_h], [0, out_h]], np.float32)
        M = cv2.getPerspectiveTransform(src, dst)
        v = cv2.warpPerspective(img, M, (dst_w, out_h), borderMode=cv2.BORDER_REFLECT)
        gain = rng.uniform(0.85, 1.15)                             # per-shot exposure
        out.append(np.clip(v.astype(np.float32) * gain, 0, 255).astype(np.uint8))
    return out
