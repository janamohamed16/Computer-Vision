"""Synthetic ID card / luggage tag photographed in harsh, mixed sunlight.

Returns the photo plus the ground-truth text mask in rectified card
coordinates, so readability can be scored without an OCR engine.
"""
from __future__ import annotations

import cv2
import numpy as np

CARD_W, CARD_H = 1000, 631
LINES = ["NAME: AHMED M. HASSAN", "GROUP: 17-B  FLIGHT MS641", "TAG NO: 4418 2093 77", "HOTEL: AL SAFWA 12"]


def card() -> tuple[np.ndarray, np.ndarray]:
    img = np.full((CARD_H, CARD_W, 3), (235, 240, 242), np.uint8)
    cv2.rectangle(img, (0, 0), (CARD_W, 90), (120, 80, 20), -1)            # header band
    cv2.putText(img, "PILGRIM ID", (30, 65), cv2.FONT_HERSHEY_DUPLEX, 1.6, (255, 255, 255), 3)
    cv2.rectangle(img, (40, 130), (250, 400), (170, 170, 175), -1)        # photo box
    text = np.zeros((CARD_H, CARD_W), np.uint8)
    for k, line in enumerate(LINES):
        org = (290, 170 + 70 * k)
        cv2.putText(img, line, org, cv2.FONT_HERSHEY_SIMPLEX, 1.05, (25, 25, 25), 3, cv2.LINE_AA)
        cv2.putText(text, line, org, cv2.FONT_HERSHEY_SIMPLEX, 1.05, 255, 3, cv2.LINE_AA)
    return img, text


def harsh_photo(seed: int = 0, out=(1280, 960)) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (photo, true corners TL TR BR BL, rectified text mask)."""
    rng = np.random.default_rng(seed)
    c, text = card()
    W, H = out
    src = np.array([[0, 0], [CARD_W, 0], [CARD_W, CARD_H], [0, CARD_H]], np.float32)
    cx, cy, s = W / 2, H / 2, 0.75 * W / CARD_W
    dst = np.array([[cx - CARD_W * s / 2, cy - CARD_H * s / 2], [cx + CARD_W * s / 2, cy - CARD_H * s / 2],
                    [cx + CARD_W * s / 2, cy + CARD_H * s / 2], [cx - CARD_W * s / 2, cy + CARD_H * s / 2]])
    dst = (dst + rng.uniform(-70, 70, dst.shape)).astype(np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    bg = np.zeros((H, W, 3), np.uint8)
    bg[:] = (60, 120, 170)                                                   # sand-coloured ground
    photo = cv2.warpPerspective(c, M, (W, H), dst=bg, borderMode=cv2.BORDER_TRANSPARENT).astype(np.float32)
    # hard diagonal shadow (e.g. a person's shadow) covering part of the card
    yy, xx = np.mgrid[:H, :W]
    shadow = (xx + 0.6 * yy > W * 0.75).astype(np.float32)
    shadow = cv2.GaussianBlur(shadow, (0, 0), 3)
    light = 1.0 - 0.65 * shadow
    # warm sun colour cast in light, blue skylight cast in shadow
    cast_sun = np.array([0.80, 0.95, 1.15], np.float32)
    cast_shade = np.array([1.20, 1.0, 0.80], np.float32)
    cast = cast_sun * (1 - shadow[..., None]) + cast_shade * shadow[..., None]
    photo = photo * light[..., None] * cast
    # sun glare hotspot (clipping)
    d = np.hypot(xx - 0.3 * W, yy - 0.35 * H)
    photo += 120 * np.exp(-(d / (0.18 * W)) ** 2)[..., None]
    photo = np.clip(photo + rng.normal(0, 4, photo.shape), 0, 255).astype(np.uint8)
    return cv2.GaussianBlur(photo, (3, 3), 0), dst, text
