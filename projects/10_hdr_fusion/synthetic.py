"""A synthetic high-contrast desert scene and its exposure bracket.

The ground-truth radiance spans ~14 stops: bright sky and sunlit sand next to
a deep doorway shadow. One exposure has a walking person (for ghosting).
"""
from __future__ import annotations

import cv2
import numpy as np

from hdr import linear_to_srgb


def radiance(w: int = 640, h: int = 420, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    E = np.zeros((h, w, 3), np.float32)
    yy, xx = np.mgrid[:h, :w]
    E[:] = (0.9, 0.75, 0.55)                                            # sky (BGR)
    E[int(0.45 * h):] = (0.35, 0.55, 0.75)                              # sunlit sand
    E *= 40.0
    # sun disc
    E += (2000.0 * np.exp(-((xx - 0.8 * w) ** 2 + (yy - 0.15 * h) ** 2) / (2 * 8 ** 2)))[..., None]
    # building wall in sun with texture
    E[int(0.2 * h):int(0.85 * h), int(0.1 * w):int(0.55 * w)] = (24.0, 32.0, 40.0)
    # dark doorway / shadow with detail inside (~1/700 of the sunlit wall)
    y0, y1, x0, x1 = int(0.4 * h), int(0.85 * h), int(0.22 * w), int(0.42 * w)
    E[y0:y1, x0:x1] = 0.05
    for k in range(6):                                                  # shelves / text in the dark
        cv2.rectangle(E, (x0 + 10, y0 + 15 + k * 30), (x1 - 10, y0 + 25 + k * 30), (0.16, 0.13, 0.10), -1)
    tex = cv2.resize(rng.normal(1, 0.08, (h // 6, w // 6, 1)).astype(np.float32), (w, h))[..., None]
    return np.maximum(E * tex, 1e-5)


def capture(E: np.ndarray, t: float, rng: np.random.Generator, person_x: int | None = None) -> np.ndarray:
    lin = E * t
    if person_x is not None:   # a person (dark silhouette, sunlit) walking in this frame only
        lin = lin.copy()
        h = E.shape[0]
        cv2.rectangle(lin, (person_x, int(0.45 * h)), (person_x + 25, int(0.9 * h)), (3.0 * t, 2.5 * t, 2.0 * t), -1)
    lin = lin + rng.normal(0, 0.002, lin.shape)                         # sensor noise
    return linear_to_srgb(lin)


def bracket(times=(1 / 2, 1 / 8, 1 / 32, 1 / 128, 1 / 512), seed: int = 0, ghost: bool = True):
    """Returns (images, times, true radiance)."""
    rng = np.random.default_rng(seed)
    E = radiance(seed=seed)
    imgs = []
    for k, t in enumerate(times):
        px = 470 if (ghost and k == 1) else None
        imgs.append(capture(E, t, rng, px))
    return imgs, np.array(times), E
