"""Fill a template like a student would and photograph it at an angle."""
from __future__ import annotations

import cv2
import numpy as np

from template import LETTERS, PAGE_H, PAGE_W, Layout, render


def fill(layout: Layout, answers: list[str | None], rng: np.random.Generator,
         faint: dict[int, str] | None = None, extra: dict[int, str] | None = None) -> np.ndarray:
    """Pen marks: ``answers`` per question (None = blank); ``faint`` = light
    erasure-like marks; ``extra`` = a second full mark (multiple answers)."""
    page = cv2.cvtColor(render(layout), cv2.COLOR_GRAY2BGR)
    centres = layout.bubble_centres()
    r = layout.bubble_r

    def mark(q, letter, shade):
        c = LETTERS.index(letter)
        x, y = centres[q, c]
        jitter = rng.normal(0, 1.5, 2)
        rr = int(r * rng.uniform(0.8, 0.95))
        cv2.ellipse(page, (int(x + jitter[0]), int(y + jitter[1])), (rr, int(rr * rng.uniform(0.85, 1.0))),
                    float(rng.uniform(0, 180)), 0, 360, (shade, shade, int(shade * 0.6) + 40), -1, cv2.LINE_AA)

    for q, a in enumerate(answers):
        if a:
            mark(q, a, int(rng.integers(20, 60)))
    for q, a in (faint or {}).items():
        mark(q, a, 185)
    for q, a in (extra or {}).items():
        mark(q, a, 40)
    return page


def photograph(page: np.ndarray, seed: int = 0, out=(1100, 1500)) -> np.ndarray:
    rng = np.random.default_rng(seed)
    W, H = out
    src = np.array([[0, 0], [PAGE_W, 0], [PAGE_W, PAGE_H], [0, PAGE_H]], np.float32)
    s = 0.8 * min(W / PAGE_W, H / PAGE_H)
    cx, cy = W / 2, H / 2
    dst = np.array([[cx - PAGE_W * s / 2, cy - PAGE_H * s / 2], [cx + PAGE_W * s / 2, cy - PAGE_H * s / 2],
                    [cx + PAGE_W * s / 2, cy + PAGE_H * s / 2], [cx - PAGE_W * s / 2, cy + PAGE_H * s / 2]])
    dst = (dst + rng.uniform(-50, 50, (4, 2))).astype(np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    bg = np.full((H, W, 3), (90, 110, 130), np.uint8)
    photo = cv2.warpPerspective(page, M, (W, H), dst=bg, borderMode=cv2.BORDER_TRANSPARENT)
    shade = np.linspace(0.8, 1.0, W, dtype=np.float32)[None, :, None]
    photo = np.clip(photo * shade + rng.normal(0, 4, photo.shape), 0, 255).astype(np.uint8)
    return cv2.GaussianBlur(photo, (3, 3), 0)
