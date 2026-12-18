"""Synthetic "face" crops and clips with face-swap-like blending artifacts.

Fakes paste an inner face region from another identity with a slight
colour mismatch, a resampling blur and a soft blending seam: the classic
low-level traces detectors learn. Only for smoke tests; use FaceForensics++
(request access, check its terms) or similar for real experiments.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def face(rng, size=160) -> np.ndarray:
    skin = np.array([rng.integers(60, 140), rng.integers(110, 180), rng.integers(150, 230)], np.float32)
    img = np.empty((size, size, 3), np.float32)
    img[:] = rng.integers(40, 200, 3)                                   # background
    c = (size // 2, size // 2)
    cv2.ellipse(img, c, (int(size * 0.3), int(size * 0.4)), 0, 0, 360, skin.tolist(), -1, cv2.LINE_AA)
    eye_y = int(size * 0.42)
    for dx in (-1, 1):
        cv2.ellipse(img, (c[0] + dx * int(size * 0.12), eye_y), (int(size * 0.05), int(size * 0.025)),
                    0, 0, 360, (40, 40, 40), -1, cv2.LINE_AA)
    cv2.ellipse(img, (c[0], int(size * 0.68)), (int(size * 0.1), int(size * 0.03)), 0, 0, 360,
                (60, 60, 150), -1, cv2.LINE_AA)
    cv2.line(img, (c[0], eye_y + 5), (c[0] - 4, int(size * 0.58)), (skin * 0.8).tolist(), 2)
    tex = cv2.resize(rng.normal(0, 6, (size // 2, size // 2, 3)).astype(np.float32), (size, size))
    return np.clip(img + tex + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)


def swap(target: np.ndarray, source: np.ndarray, rng) -> np.ndarray:
    size = target.shape[0]
    mask = np.zeros((size, size), np.float32)
    cv2.ellipse(mask, (size // 2, int(size * 0.55)), (int(size * 0.22), int(size * 0.28)), 0, 0, 360, 1, -1)
    mask = cv2.GaussianBlur(mask, (0, 0), size * 0.03)[..., None]
    src = cv2.resize(cv2.resize(source, (size // 3, size // 3)), (size, size))   # resampling blur
    src = np.clip(src.astype(np.float32) * rng.choice([0.8, 1.2], 3) * rng.uniform(0.95, 1.05, 3), 0, 255)  # colour mismatch
    return (target * (1 - mask) + src * mask).astype(np.uint8)


def make_dataset(root: str | Path, per_class: int = 80, size: int = 128, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    root = Path(root)
    for label in ("real", "fake"):
        (root / label).mkdir(parents=True, exist_ok=True)
    for i in range(per_class):
        cv2.imwrite(str(root / "real" / f"r{i:03d}.jpg"), face(rng, size))
        cv2.imwrite(str(root / "fake" / f"f{i:03d}.jpg"), swap(face(rng, size), face(rng, size), rng))
    return root


def make_videos(root: str | Path, n: int = 4, frames: int = 20, size: int = 128, seed: int = 1) -> Path:
    """real/*.mp4 and fake/*.mp4 clips: one identity with slight motion per clip."""
    rng = np.random.default_rng(seed)
    root = Path(root)
    for label in ("real", "fake"):
        (root / label).mkdir(parents=True, exist_ok=True)
        for v in range(n):
            base, other = face(rng, size), face(rng, size)
            w = cv2.VideoWriter(str(root / label / f"{label}_{v}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                10, (size, size))
            for t in range(frames):
                M = np.float32([[1, 0, 3 * np.sin(t / 3)], [0, 1, 2 * np.cos(t / 4)]])
                f = cv2.warpAffine(base, M, (size, size), borderMode=cv2.BORDER_REFLECT)
                if label == "fake":
                    f = swap(f, cv2.warpAffine(other, M, (size, size), borderMode=cv2.BORDER_REFLECT), rng)
                w.write(f)
            w.release()
    return root
