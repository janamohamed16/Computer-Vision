"""Create the bundled simulated-Bayer samples (and their ground-truth RGB).

Run once (the app also does it on first start):  python make_samples.py
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

import isp

SAMPLES_DIR = Path(__file__).parent / "samples"

# a typical daylight-ish camera matrix (rows sum to 1): boosts saturation
CCM = [[1.6, -0.45, -0.15], [-0.25, 1.5, -0.25], [-0.05, -0.55, 1.6]]


def colour_chart(w: int = 600, h: int = 400) -> np.ndarray:
    """A colour-checker-like chart plus gradients and fine lines (demosaic stress test)."""
    rng = np.random.default_rng(1)
    img = np.zeros((h, w, 3), np.uint8)
    patches = rng.integers(20, 235, (4, 6, 3))
    patches[3] = np.linspace(30, 240, 6)[:, None].astype(int)        # grey row
    ph, pw = h * 2 // 3 // 4, w // 6
    for r in range(4):
        for c in range(6):
            img[r * ph:(r + 1) * ph, c * pw:(c + 1) * pw] = patches[r, c]
            cv2.rectangle(img, (c * pw, r * ph), ((c + 1) * pw - 1, (r + 1) * ph - 1), (0, 0, 0), 3)
    y0 = 4 * ph
    for x in range(w):                                                # hue sweep
        hsv = np.uint8([[[int(180 * x / w), 200, 220]]])
        img[y0:y0 + 40, x] = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)[0, 0]
    for x in range(0, w, 4):                                          # fine lines -> zipper/moire
        cv2.line(img, (x, y0 + 50), (x + 40, h), (255, 255, 255), 1)
    return img


def scene(w: int = 600, h: int = 400) -> np.ndarray:
    """A sunset-ish landscape."""
    img = np.zeros((h, w, 3), np.float32)
    for y in range(h):
        t = y / h
        img[y] = (255 * (0.9 - 0.3 * t), 160 * (1 - t) + 60, 120 + 100 * t) if t < 0.6 else (70, 110, 50)
    cv2.circle(img, (int(0.7 * w), int(0.45 * h)), 40, (255, 230, 150), -1)
    pts = np.array([[0, int(0.6 * h)], [int(0.3 * w), int(0.35 * h)], [int(0.55 * w), int(0.6 * h)]])
    cv2.fillPoly(img, [pts], (90, 80, 100))
    return img.clip(0, 255).astype(np.uint8)


def ensure_samples(force: bool = False) -> list[Path]:
    SAMPLES_DIR.mkdir(exist_ok=True)
    out = []
    for name, rgb in (("colour_chart", colour_chart()), ("sunset_scene", scene())):
        p = SAMPLES_DIR / f"{name}.npy"
        if force or not p.exists():
            # the camera's raw colour is the inverse CCM of the true sRGB-linear colour
            lin = isp.srgb_to_linear(rgb.astype(np.float32) / 255)
            cam = np.clip(lin @ np.linalg.inv(np.array(CCM, np.float32)).T, 0, 1)
            cam8 = (isp.linear_to_srgb(cam) * 255 + 0.5).astype(np.uint8)
            raw, meta = isp.simulate_raw(cam8, isp.RawMeta(ccm=CCM), noise=0.002)
            np.save(p, raw)
            meta.save(p.with_suffix(".json"))
            # reference = what an ideal ISP would produce from this sensor
            # (colours outside the sensor's range are clipped, as on a real camera)
            cam_lin = isp.srgb_to_linear(cam8.astype(np.float32) / 255)
            ref = (isp.linear_to_srgb(np.clip(cam_lin @ np.array(CCM, np.float32).T, 0, 1)) * 255 + 0.5)
            cv2.imwrite(str(SAMPLES_DIR / f"{name}_reference.png"),
                        cv2.cvtColor(ref.astype(np.uint8), cv2.COLOR_RGB2BGR))
        out.append(p)
    return out


if __name__ == "__main__":
    for p in ensure_samples(force=True):
        print("wrote", p)
