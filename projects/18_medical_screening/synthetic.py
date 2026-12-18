"""Synthetic retina-like images with 0-4 severity grades (imbalanced), laid
out like data.py's APTOS output (train/val ImageFolder + manifest.csv).

Grade 0: no lesions. Higher grades: more microaneurysms (red dots), then
haemorrhages (blots) and hard exudates (yellow). Grade 1 is deliberately
subtle so per-grade recall shows the typical "mild cases are missed" pattern.
"""
from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np

GRADE_PROBS = [0.5, 0.12, 0.2, 0.08, 0.1]       # roughly APTOS-like imbalance


def fundus(grade: int, rng, size: int = 160) -> np.ndarray:
    img = np.zeros((size, size, 3), np.uint8)
    c = (size // 2, size // 2)
    R = int(size * 0.46)
    base = np.array([rng.integers(20, 50), rng.integers(60, 100), rng.integers(150, 210)])
    yy, xx = np.mgrid[:size, :size]
    d = np.hypot(xx - c[0], yy - c[1]) / R
    shade = np.clip(1.1 - 0.5 * d ** 2, 0, 1)[..., None]
    img = (base * shade).astype(np.uint8)
    img[d > 1] = 0
    od = (c[0] + int(rng.integers(20, 35)) * (1 if rng.random() < 0.5 else -1), c[1])
    cv2.circle(img, od, int(size * 0.08), (150, 200, 240), -1, cv2.LINE_AA)       # optic disc
    for k in range(6):                                                           # vessels
        ang = rng.uniform(0, 2 * np.pi)
        pts = [od]
        for s in range(1, 6):
            ang += rng.uniform(-0.4, 0.4)
            pts.append((int(od[0] + s * 14 * np.cos(ang)), int(od[1] + s * 14 * np.sin(ang))))
        cv2.polylines(img, [np.array(pts)], False, (30, 40, 120), 2, cv2.LINE_AA)
    inside = lambda: (int(c[0] + rng.uniform(-0.7, 0.7) * R), int(c[1] + rng.uniform(-0.7, 0.7) * R))
    if grade >= 1:
        for _ in range(int(rng.integers(2, 5)) * grade):
            cv2.circle(img, inside(), 1 if grade == 1 else 2, (20, 20, 110), -1)  # microaneurysms
    if grade >= 2:
        for _ in range(grade * 2):
            cv2.circle(img, inside(), int(rng.integers(3, 6)), (15, 15, 90), -1)  # haemorrhages
    if grade >= 3:
        for _ in range(grade * 3):
            cv2.circle(img, inside(), int(rng.integers(2, 4)), (90, 220, 235), -1)  # exudates
    img = np.clip(img + rng.normal(0, 4, img.shape) * (d[..., None] <= 1), 0, 255).astype(np.uint8)
    return cv2.GaussianBlur(img, (3, 3), 0)


def make_dataset(root: str | Path, n: int = 400, val_frac: float = 0.25, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    root = Path(root)
    rows = []
    for i in range(n):
        g = int(rng.choice(5, p=GRADE_PROBS))
        split = "val" if rng.random() < val_frac else "train"
        label = "normal" if g == 0 else "abnormal"
        p = root / split / label / f"img_{i:04d}.png"
        p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(p), fundus(g, rng))
        rows.append({"file": p.name, "split": split, "label": label, "grade": g})
    with open(root / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file", "split", "label", "grade"])
        w.writeheader(); w.writerows(rows)
    return root
