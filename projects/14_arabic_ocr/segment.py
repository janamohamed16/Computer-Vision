"""Classical preprocessing (Week 14): binarize -> connected components ->
merge dots/hamza with their letter body -> right-to-left ordering -> crops.

Arabic letters carry separate dots (ب ت ث ...), so a raw connected-component
pass returns too many pieces. Small components are attached to the body
they overlap most horizontally. This works for isolated-form writing
(the AHCD/Hijja setting, and hand-printed forms with boxed letters). Fully
cursive words need a learned segmenter; see README.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Glyph:
    x: int
    y: int
    w: int
    h: int
    crop: np.ndarray       # white-on-black, square, ``size`` x ``size``


def binarize(gray: np.ndarray) -> np.ndarray:
    """White ink on black, whatever the input polarity."""
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    _, bw = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if (bw > 0).mean() > 0.5:          # paper is white -> invert
        bw = 255 - bw
    return cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))


def components(bw: np.ndarray, min_area: int = 4) -> list[tuple[int, int, int, int, int]]:
    n, lab, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    return [tuple(int(v) for v in stats[i, :5]) + (i,) for i in range(1, n)
            if stats[i, cv2.CC_STAT_AREA] >= min_area], lab


def group_glyphs(bw: np.ndarray, dot_frac: float = 0.2) -> list[list[int]]:
    """Group component labels into letters. Returns lists of label ids, RTL order."""
    comps, _ = components(bw)
    if not comps:
        return []
    areas = np.array([c[4] for c in comps])
    big = areas >= dot_frac * np.median(areas[areas >= np.percentile(areas, 50)])
    bodies = [c for c, b in zip(comps, big) if b]
    marks = [c for c, b in zip(comps, big) if not b]
    groups = {c[5]: [c[5]] for c in bodies}
    boxes = {c[5]: [c[0], c[1], c[0] + c[2], c[1] + c[3]] for c in bodies}
    for m in marks:
        mx0, mx1 = m[0], m[0] + m[2]
        best, best_ov = None, -1e9
        for b in bodies:
            bx0, bx1 = b[0], b[0] + b[2]
            ov = min(mx1, bx1) - max(mx0, bx0)         # horizontal overlap (can be negative)
            if ov > best_ov:
                best, best_ov = b, ov
        if best is not None and best_ov > -0.5 * m[2]:
            groups[best[5]].append(m[5])
            bx = boxes[best[5]]
            boxes[best[5]] = [min(bx[0], m[0]), min(bx[1], m[1]), max(bx[2], m[0] + m[2]),
                              max(bx[3], m[1] + m[3])]
    order = sorted(groups, key=lambda k: -(boxes[k][0] + boxes[k][2]) / 2)   # right to left
    return [groups[k] for k in order]


def square_crop(mask: np.ndarray, size: int = 32, pad_frac: float = 0.12) -> np.ndarray:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return np.zeros((size, size), np.uint8)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    crop = mask[y0:y1, x0:x1]
    s = max(crop.shape)
    pad = int(s * pad_frac)
    canvas = np.zeros((s + 2 * pad, s + 2 * pad), np.uint8)
    oy, ox = pad + (s - crop.shape[0]) // 2, pad + (s - crop.shape[1]) // 2
    canvas[oy:oy + crop.shape[0], ox:ox + crop.shape[1]] = crop
    return cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)


def segment(img: np.ndarray, size: int = 32) -> list[Glyph]:
    bw = binarize(img)
    _, lab = components(bw)
    out = []
    for labels in group_glyphs(bw):
        m = np.isin(lab, labels).astype(np.uint8) * 255
        ys, xs = np.nonzero(m)
        out.append(Glyph(int(xs.min()), int(ys.min()), int(np.ptp(xs) + 1), int(np.ptp(ys) + 1),
                         square_crop(m, size)))
    return out


def split_words(glyphs: list[Glyph], gap_factor: float = 1.2) -> list[list[Glyph]]:
    """Split an RTL glyph sequence into words where the gap is unusually wide."""
    if not glyphs:
        return []
    gaps = [g_prev.x - (g.x + g.w) for g_prev, g in zip(glyphs, glyphs[1:])]
    thresh = gap_factor * np.median([g.w for g in glyphs])
    words, cur = [], [glyphs[0]]
    for gap, g in zip(gaps, glyphs[1:]):
        if gap > thresh:
            words.append(cur)
            cur = []
        cur.append(g)
    words.append(cur)
    return words
