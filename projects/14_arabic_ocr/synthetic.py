"""Font-rendered Arabic letters (isolated forms) with handwriting-like jitter.

Only for smoke tests and the demo; train real models on AHCD / Hijja.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from data import FOLDERS, LETTERS

FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSerif.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSerifBold.ttf",
    "C:/Windows/Fonts/arial.ttf", "/Library/Fonts/Arial Unicode.ttf",
]


def fonts() -> list[str]:
    found = [f for f in FONT_CANDIDATES if Path(f).exists()]
    if not found:
        raise RuntimeError("no font with Arabic glyphs found; edit FONT_CANDIDATES")
    return found


def render_letter(ch: str, font_path: str, size: int = 64, rng=None) -> np.ndarray:
    """White-on-black glyph, jittered (scale, rotation, shear, stroke width)."""
    rng = rng or np.random.default_rng()
    canvas = Image.new("L", (size * 2, size * 2), 0)
    f = ImageFont.truetype(font_path, int(size * rng.uniform(0.7, 1.0)))
    d = ImageDraw.Draw(canvas)
    bbox = d.textbbox((0, 0), ch, font=f)
    w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    d.text(((size * 2 - w) / 2 - bbox[0], (size * 2 - h) / 2 - bbox[1]), ch, fill=255, font=f)
    img = np.array(canvas)
    k = int(rng.integers(0, 3))
    if k:
        img = cv2.dilate(img, np.ones((k + 1, k + 1), np.uint8))
    M = cv2.getRotationMatrix2D((size, size), float(rng.uniform(-10, 10)), 1.0)
    M[0, 1] += rng.uniform(-0.2, 0.2)
    return cv2.warpAffine(img, M, (size * 2, size * 2))


def make_dataset(root: str | Path, per_class: int = 30, seed: int = 0) -> Path:
    from segment import square_crop
    rng = np.random.default_rng(seed)
    root = Path(root)
    fl = fonts()
    for idx, ch in enumerate(LETTERS):
        d = root / FOLDERS[idx]
        d.mkdir(parents=True, exist_ok=True)
        for i in range(per_class):
            g = render_letter(ch, fl[i % len(fl)], rng=rng)
            cv2.imwrite(str(d / f"{i:03d}.png"), square_crop(g, 32))
    return root


def render_words(words: list[str], seed: int = 0, letter_px: int = 48) -> np.ndarray:
    """Black-on-white line of words written right-to-left with *isolated* letters."""
    rng = np.random.default_rng(seed)
    fl = fonts()
    glyphs = []
    for wi, w in enumerate(words):
        for ch in w:
            g = render_letter(ch, fl[0], size=letter_px, rng=rng)
            ys, xs = np.nonzero(g)
            glyphs.append(g[:, xs.min():xs.max() + 1])
        if wi < len(words) - 1:
            glyphs.append(np.zeros((letter_px * 2, int(letter_px * 1.6)), np.uint8))   # word gap
    sep = np.zeros((letter_px * 2, int(letter_px * 0.35)), np.uint8)
    parts = []
    for g in glyphs:
        parts += [g, sep]
    line = np.hstack(parts[::-1])          # RTL: first letter ends up rightmost
    line = cv2.copyMakeBorder(line, 10, 10, 20, 20, cv2.BORDER_CONSTANT, value=0)
    return 255 - line
