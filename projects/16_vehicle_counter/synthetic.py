"""Synthetic junction clip seen from an elevated camera, with ground truth.

Vehicles are drawn on a top-down ground plane (metres) and warped into the
camera view, so the image->ground homography is known exactly.
"""
from __future__ import annotations

import cv2
import numpy as np

PPM = 12                      # ground image pixels per metre
ROAD_L, ROAD_W = 60.0, 15.0   # metres
FRAME = (960, 540)
# where the ground rectangle's corners land in the camera image (TL TR BR BL)
IMAGE_CORNERS = np.float32([[180, 120], [800, 120], [950, 500], [10, 500]])
LANES = {"A->B": [2.0, 5.5], "B->A": [9.5, 13.0]}   # lane centre Y (m)
SIZES = {"car": (4.5, 1.8), "bus": (12.0, 2.5), "truck": (8.0, 2.5), "motorcycle": (2.0, 0.8)}
PAINT = {"car": (40, 40, 200), "bus": (0, 160, 230), "truck": (200, 120, 40), "motorcycle": (150, 40, 150)}


def world_to_image_H() -> np.ndarray:
    world = np.float32([[0, 0], [ROAD_L, 0], [ROAD_L, ROAD_W], [0, ROAD_W]])
    return cv2.getPerspectiveTransform(world, IMAGE_CORNERS)


def ground_json() -> dict:
    return {"image": IMAGE_CORNERS.tolist(), "world_m": [[0, 0], [ROAD_L, 0], [ROAD_L, ROAD_W], [0, ROAD_W]]}


def road() -> np.ndarray:
    W, H = int(ROAD_L * PPM), int(ROAD_W * PPM)
    g = np.full((H, W, 3), (80, 82, 85), np.uint8)
    for y in (0.3, 7.5, 14.7):
        cv2.line(g, (0, int(y * PPM)), (W, int(y * PPM)), (230, 230, 230), 2)
    for x in range(0, W, 6 * PPM):
        for y in (3.75, 11.25):
            cv2.line(g, (x, int(y * PPM)), (x + 3 * PPM, int(y * PPM)), (210, 210, 210), 2)
    return g


def schedule(n_frames: int, fps: float, rng) -> list[dict]:
    kinds = ["car"] * 6 + ["bus"] * 2 + ["truck"] * 2 + ["motorcycle"] * 3
    rng.shuffle(kinds)
    out = []
    for k, kind in enumerate(kinds):
        direction = "A->B" if k % 2 == 0 else "B->A"
        speed = float(rng.uniform(25, 55)) / 3.6                       # m/s
        lane = LANES[direction][int(rng.integers(0, 2))]
        start = int(k * n_frames * 0.6 / len(kinds) + rng.integers(0, 8))
        out.append({"kind": kind, "dir": direction, "speed": speed, "lane": lane, "start": start})
    return out


def make_clip(path: str, n_frames: int = 240, fps: float = 15, seed: int = 0) -> list[dict]:
    """Writes the clip; returns the vehicle list (kind, direction, speed m/s)."""
    rng = np.random.default_rng(seed)
    base = road()
    vehicles = schedule(n_frames, fps, rng)
    H = world_to_image_H()
    S = np.diag([1 / PPM, 1 / PPM, 1])                               # ground px -> metres
    M = H @ S
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, FRAME)
    bg = np.full((FRAME[1], FRAME[0], 3), (70, 110, 80), np.uint8)
    for t in range(n_frames):
        g = base.copy()
        for v in vehicles:
            dt = (t - v["start"]) / fps
            if dt < 0:
                continue
            L, Wd = SIZES[v["kind"]]
            x = -L + v["speed"] * dt if v["dir"] == "A->B" else ROAD_L + L - v["speed"] * dt
            if x < -L - 1 or x > ROAD_L + L + 1:
                continue
            p0 = (int((x - L / 2) * PPM), int((v["lane"] - Wd / 2) * PPM))
            p1 = (int((x + L / 2) * PPM), int((v["lane"] + Wd / 2) * PPM))
            cv2.rectangle(g, p0, p1, PAINT[v["kind"]], -1)
            front = p1[0] - int(0.25 * L * PPM) if v["dir"] == "A->B" else p0[0] + int(0.1 * L * PPM)
            cv2.rectangle(g, (front, p0[1] + 2), (front + int(0.15 * L * PPM), p1[1] - 2), (30, 30, 30), -1)
        frame = cv2.warpPerspective(g, M, FRAME, dst=bg.copy(), borderMode=cv2.BORDER_TRANSPARENT)
        frame = np.clip(frame + rng.normal(0, 3, frame.shape), 0, 255).astype(np.uint8)
        w.write(frame)
    w.release()
    return vehicles


def crop_dataset(root, per_class: int = 60, seed: int = 0):
    """Top-down vehicle crops per class (ImageFolder) for the CNN smoke test."""
    from pathlib import Path
    rng = np.random.default_rng(seed)
    root = Path(root)
    for kind, (L, Wd) in SIZES.items():
        (root / kind).mkdir(parents=True, exist_ok=True)
        for i in range(per_class):
            s = rng.uniform(0.8, 1.2)
            img = np.full((int(4 * PPM), int(14 * PPM), 3), (80, 82, 85), np.uint8)
            c = np.array(img.shape[1::-1]) / 2
            p0 = (int(c[0] - L * s * PPM / 2), int(c[1] - Wd * s * PPM / 2))
            p1 = (int(c[0] + L * s * PPM / 2), int(c[1] + Wd * s * PPM / 2))
            col = tuple(int(v) for v in np.clip(np.array(PAINT[kind]) + rng.integers(-40, 40, 3), 0, 255))
            cv2.rectangle(img, p0, p1, col, -1)
            img = img[max(0, p0[1] - 4):p1[1] + 4, max(0, p0[0] - 4):p1[0] + 4]
            if rng.random() < 0.5:
                img = img[:, ::-1]
            cv2.imwrite(str(root / kind / f"{i:03d}.jpg"), img)
    return root
