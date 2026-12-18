"""Synthetic fixed-camera car park clip with known per-bay occupancy."""
from __future__ import annotations

import cv2
import numpy as np

W, H = 960, 540
ROWS = [  # (prefix, quad TL TR BR BL, n bays)
    ("A", np.array([[80, 90], [880, 90], [880, 220], [80, 220]], np.float32), 8),
    ("B", np.array([[80, 320], [880, 320], [880, 450], [80, 450]], np.float32), 8),
]


def lot_background(rng) -> np.ndarray:
    img = np.full((H, W, 3), (88, 90, 92), np.uint8)
    tex = cv2.resize(rng.normal(0, 7, (H // 4, W // 4, 1)).astype(np.float32), (W, H))[..., None]
    img = np.clip(img + tex, 0, 255).astype(np.uint8)
    for _, q, n in ROWS:
        tl, tr, br, bl = q
        for k in range(n + 1):
            a = k / n
            p0, p1 = tl + a * (tr - tl), bl + a * (br - bl)
            cv2.line(img, tuple(p0.astype(int)), tuple(p1.astype(int)), (235, 235, 235), 3)
        cv2.line(img, tuple(bl.astype(int)), tuple(br.astype(int)), (235, 235, 235), 3)
    return img


def draw_car(img, centre, w, h, color):
    x, y = centre
    cv2.rectangle(img, (int(x - w / 2), int(y - h / 2)), (int(x + w / 2), int(y + h / 2)), color, -1)
    dark = tuple(int(c * 0.4) for c in color)
    cv2.rectangle(img, (int(x - w / 2 + 6), int(y - h / 2 + 14)), (int(x + w / 2 - 6), int(y - h / 6)), dark, -1)
    cv2.rectangle(img, (int(x - w / 2 + 6), int(y + h / 5)), (int(x + w / 2 - 6), int(y + h / 2 - 10)), dark, -1)
    cv2.rectangle(img, (int(x - w / 2), int(y - h / 2)), (int(x + w / 2), int(y + h / 2)), (20, 20, 20), 1)


def bay_centres():
    out = []
    for prefix, q, n in ROWS:
        tl, tr, br, bl = q
        for k in range(n):
            a = (k + 0.5) / n
            out.append(((tl + a * (tr - tl)) + (bl + a * (br - bl))) / 2)
    return np.array(out)


def make_clip(path: str, n_frames: int = 300, seed: int = 0, empty_path: str | None = None) -> np.ndarray:
    """Write the clip; returns ground truth occupancy (n_frames, n_bays).

    ``empty_path`` also saves a frame of the empty car park.
    """
    rng = np.random.default_rng(seed)
    bg = lot_background(rng)
    if empty_path:
        cv2.imwrite(empty_path, bg)
    centres = bay_centres()
    nb = len(centres)
    # each bay: occupied interval [arrive, leave) (or never)
    arrive = rng.integers(-100, n_frames, nb)
    leave = arrive + rng.integers(60, 400, nb)
    colors = [tuple(int(c) for c in rng.integers(30, 230, 3)) for _ in range(nb)]
    gt = np.zeros((n_frames, nb), bool)
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 10, (W, H))
    for t in range(n_frames):
        img = bg.copy()
        for k in range(nb):
            if arrive[k] <= t < leave[k]:
                draw_car(img, centres[k], 70, 110, colors[k])
                gt[t, k] = True
        # a pedestrian crossing row A (should NOT flip any bay)
        px = int(80 + (t * 6) % 800)
        cv2.circle(img, (px, 155), 10, (40, 40, 160), -1)
        # slow lighting drift (cloud)
        gain = 0.9 + 0.15 * np.sin(2 * np.pi * t / n_frames)
        img = np.clip(img.astype(np.float32) * gain + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)
        w.write(img)
    w.release()
    return gt
