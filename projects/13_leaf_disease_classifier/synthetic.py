"""Synthetic leaf images in ImageFolder layout, for smoke tests and demos.

Classes mimic common tomato diseases: healthy, early_blight (brown spots with
concentric rings), late_blight (large dark water-soaked patches),
leaf_mold (yellow blotches), powdery_mildew (white powder). Real projects
use PlantVillage (Kaggle) plus self-captured leaves.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

CLASSES = ["healthy", "early_blight", "late_blight", "leaf_mold", "powdery_mildew"]


def leaf(rng, size=256):
    bg = np.array(rng.integers(170, 235, 3), np.uint8)
    img = np.empty((size, size, 3), np.uint8)
    img[:] = bg
    c = (size // 2 + int(rng.integers(-15, 15)), size // 2 + int(rng.integers(-15, 15)))
    axes = (int(size * rng.uniform(0.32, 0.42)), int(size * rng.uniform(0.18, 0.26)))
    ang = float(rng.uniform(0, 180))
    green = (int(rng.integers(30, 70)), int(rng.integers(120, 170)), int(rng.integers(30, 70)))
    cv2.ellipse(img, c, axes, ang, 0, 360, green, -1, cv2.LINE_AA)
    mask = np.zeros((size, size), np.uint8)
    cv2.ellipse(mask, c, axes, ang, 0, 360, 255, -1)
    # veins
    t = np.radians(ang)
    d = np.array([np.cos(t), np.sin(t)])
    p0, p1 = np.array(c) - d * axes[0], np.array(c) + d * axes[0]
    cv2.line(img, tuple(p0.astype(int)), tuple(p1.astype(int)), (90, 190, 120), 2)
    for k in np.linspace(-0.7, 0.7, 7):
        q = np.array(c) + d * axes[0] * k
        n = np.array([-d[1], d[0]])
        for s in (-1, 1):
            e = q + s * n * axes[1] * 0.9 + d * axes[0] * 0.15
            cv2.line(img, tuple(q.astype(int)), tuple(e.astype(int)), (80, 175, 110), 1)
    return img, mask


def random_points_in(mask, rng, n):
    ys, xs = np.nonzero(mask)
    idx = rng.integers(0, len(xs), n)
    return list(zip(xs[idx], ys[idx]))


def disease(img, mask, cls, rng):
    inner = cv2.erode(mask, np.ones((15, 15), np.uint8))
    if cls == "early_blight":
        for x, y in random_points_in(inner, rng, int(rng.integers(5, 11))):
            r = int(rng.integers(5, 11))
            cv2.circle(img, (x, y), r + 3, (60, 200, 210), -1)        # yellow halo
            cv2.circle(img, (x, y), r, (30, 60, 100), -1)             # brown
            cv2.circle(img, (x, y), r // 2, (20, 40, 70), 1)          # ring
    elif cls == "late_blight":
        for x, y in random_points_in(inner, rng, int(rng.integers(2, 4))):
            ax = (int(rng.integers(18, 35)), int(rng.integers(12, 25)))
            cv2.ellipse(img, (x, y), ax, float(rng.uniform(0, 180)), 0, 360, (40, 55, 60), -1)
    elif cls == "leaf_mold":
        for x, y in random_points_in(inner, rng, int(rng.integers(5, 10))):
            cv2.circle(img, (x, y), int(rng.integers(8, 16)), (70, 200, 220), -1)
    elif cls == "powdery_mildew":
        for x, y in random_points_in(inner, rng, int(rng.integers(6, 12))):
            blob = np.zeros(mask.shape, np.uint8)
            cv2.circle(blob, (x, y), int(rng.integers(8, 18)), 255, -1)
            blob = cv2.GaussianBlur(blob, (0, 0), 4)
            img[:] = np.clip(img + (blob[..., None] / 255.0) * 120, 0, 255).astype(np.uint8)
    return img


def make_dataset(root: str | Path, per_class: int = 40, size: int = 160, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    root = Path(root)
    for cls in CLASSES:
        (root / cls).mkdir(parents=True, exist_ok=True)
        for i in range(per_class):
            img, mask = leaf(rng, 256)
            img = disease(img, mask, cls, rng)
            M = cv2.getRotationMatrix2D((128, 128), float(rng.uniform(-30, 30)), 1.0)
            img = cv2.warpAffine(img, M, (256, 256), borderMode=cv2.BORDER_REPLICATE)
            img = np.clip(img * rng.uniform(0.8, 1.1) + rng.normal(0, 5, img.shape), 0, 255).astype(np.uint8)
            cv2.imwrite(str(root / cls / f"{cls}_{i:03d}.jpg"), cv2.resize(img, (size, size)))
    return root
