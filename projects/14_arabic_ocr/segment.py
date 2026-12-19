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


def group_columns(bw: np.ndarray, max_gap: int = 2) -> list[list[int]]:
    """Group components whose column ranges overlap (or are at most ``max_gap``
    px apart) into one letter. Returns lists of label ids, RTL order.

    For hand-printed (boxed) writing every letter owns its own columns, so this
    keeps dots, hamza and strokes that a child's pen broke apart with their
    letter, without the size rule of ``group_glyphs``."""
    comps, _ = components(bw)
    spans = sorted((c[0], c[0] + c[2], c[5]) for c in comps)
    groups, cur, end = [], [], -10**9
    for x0, x1, k in spans:
        if cur and x0 > end + max_gap:
            groups.append(cur)
            cur = []
        cur.append(k)
        end = max(end, x1) if len(cur) > 1 else x1
    if cur:
        groups.append(cur)
    return groups[::-1]                                   # right to left


def segment(img: np.ndarray, size: int = 32, method: str = "components", pad_frac: float = 0.12,
            grey_crops: bool = False) -> list[Glyph]:
    """``method``: "components" (connected components + dot merging by size,
    also handles letters that overlap in x) or "columns" (column grouping,
    for hand-printed letters that do not overlap)."""
    bw = binarize(img)
    _, lab = components(bw)
    if grey_crops:
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        ink = 255 - g if (bw > 0).mean() < 0.5 and g.mean() > 127 else g     # white ink on black
    out = []
    grouping = group_columns(bw) if method == "columns" else group_glyphs(bw)
    for labels in grouping:
        m = np.isin(lab, labels).astype(np.uint8) * 255
        ys, xs = np.nonzero(m)
        if grey_crops:
            # the pen's grey levels inside (a slightly grown) letter mask: keeps the
            # anti-aliased stroke width the CNN was trained on
            m = np.where(cv2.dilate(m, np.ones((3, 3), np.uint8)) > 0, ink, 0).astype(np.uint8)
        out.append(Glyph(int(xs.min()), int(ys.min()), int(np.ptp(xs) + 1), int(np.ptp(ys) + 1),
                         square_crop(m, size, pad_frac)))
    return out


def split_words(glyphs: list[Glyph], gap_factor: float = 2.5, min_gap: int = 8) -> list[list[Glyph]]:
    """Split an RTL glyph sequence into words where the gap is unusually wide:
    more than ``gap_factor`` times the median gap between letters (most gaps
    in a line are letter gaps, not word gaps)."""
    if not glyphs:
        return []
    gaps = [g_prev.x - (g.x + g.w) for g_prev, g in zip(glyphs, glyphs[1:])]
    pos = [g for g in gaps if g > 0]
    thresh = max(gap_factor * float(np.median(pos)) if pos else min_gap, min_gap)
    words, cur = [], [glyphs[0]]
    for gap, g in zip(gaps, glyphs[1:]):
        if gap > thresh:
            words.append(cur)
            cur = []
        cur.append(g)
    words.append(cur)
    return words
