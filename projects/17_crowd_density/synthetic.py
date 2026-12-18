"""Overhead crowd images with head annotations, and a filling-up crowd clip."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def crowd_image(n: int, size=(640, 480), head_px: float = 10.0, seed: int = 0,
                hotspot: tuple[float, float] | None = (0.65, 0.5)) -> tuple[np.ndarray, np.ndarray]:
    """``n`` people seen from above. Returns (image, head points)."""
    rng = np.random.default_rng(seed)
    W, H = size
    img = np.full((H, W, 3), (170, 185, 195), np.uint8)                  # marble floor
    tex = cv2.resize(rng.normal(0, 8, (H // 8, W // 8, 1)).astype(np.float32), (W, H))[..., None]
    img = np.clip(img + tex, 0, 255).astype(np.uint8)
    pts = []
    for _ in range(n):
        if hotspot is not None and rng.random() < 0.6:
            x = rng.normal(hotspot[0] * W, 0.12 * W)
            y = rng.normal(hotspot[1] * H, 0.15 * H)
        else:
            x, y = rng.uniform(0, W), rng.uniform(0, H)
        if 0 <= x < W and 0 <= y < H:
            pts.append((x, y))
    pts = np.array(pts, np.float32).reshape(-1, 2)
    r = head_px / 2
    for x, y in pts:   # white ihram / clothing (shoulders) then the head on top
        ang = float(rng.uniform(0, 180))
        cv2.ellipse(img, (int(x), int(y)), (int(r * 2.0), int(r * 1.1)), ang, 0, 360,
                    tuple(int(v) for v in rng.integers(215, 250, 3)), -1, cv2.LINE_AA)
    for x, y in pts:
        cv2.circle(img, (int(x), int(y)), int(r * rng.uniform(0.85, 1.1)),
                   tuple(int(v) for v in rng.integers(20, 70, 3)), -1, cv2.LINE_AA)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    return img, pts


def make_points_dataset(root: str | Path, n_images: int = 20, seed: int = 0) -> Path:
    """images/ + points/ layout (see density.load_points_folder)."""
    root = Path(root)
    (root / "images").mkdir(parents=True, exist_ok=True)
    (root / "points").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    for k in range(n_images):
        img, pts = crowd_image(int(rng.integers(30, 350)), seed=seed * 1000 + k,
                               hotspot=(float(rng.uniform(0.3, 0.7)), float(rng.uniform(0.3, 0.7))))
        cv2.imwrite(str(root / "images" / f"img_{k:03d}.jpg"), img)
        np.savetxt(root / "points" / f"img_{k:03d}.txt", pts, fmt="%.1f")
    return root


def make_filling_clip(path: str, seconds: int = 30, fps: int = 5, start: int = 40, end: int = 400,
                      surge_at: float = 0.5) -> list[int]:
    """Crowd grows slowly, then surges after ``surge_at`` of the clip. Returns true counts."""
    counts = []
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (640, 480))
    n_frames = seconds * fps
    for t in range(n_frames):
        f = t / n_frames
        n = start + (end - start) * (0.15 * f / surge_at if f < surge_at else
                                     0.15 + 0.85 * (f - surge_at) / (1 - surge_at))
        img, pts = crowd_image(int(n), seed=7)          # same seed -> people stay put, new ones arrive
        counts.append(len(pts))
        w.write(img)
    w.release()
    return counts
