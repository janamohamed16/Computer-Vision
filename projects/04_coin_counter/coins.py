"""Egyptian Currency Coin Counter & Sorter (Project 4).

Pipeline: Gaussian blur -> HoughCircles -> metric calibration from a reference
object (printed ArUco marker of known size, or a known px/mm) -> diameter-based
denomination binning -> colour check (stretch goal) -> total value.

Usage:
    python coins.py photo.jpg --marker-mm 40 -o outputs/annotated.jpg
    python coins.py photo.jpg --px-per-mm 7.9

IMPORTANT: diameters in ``COINS`` are nominal values for the current series.
Measure your own coins with calipers and edit the table if needed: the
binning is only as good as these numbers.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # this folder, for cvcommon/

import cv2
import numpy as np

from cvcommon.calib import detect_markers
from cvcommon.io import imread, imwrite, put_label


@dataclass(frozen=True)
class CoinSpec:
    name: str
    value_egp: float
    diameter_mm: float
    look: str          # "bimetal" (silver centre, gold ring), "gold", "silver"


COINS = [
    CoinSpec("1 EGP", 1.00, 25.0, "bimetal"),
    CoinSpec("50 pt", 0.50, 23.0, "gold"),
    CoinSpec("25 pt", 0.25, 21.0, "silver"),
    CoinSpec("10 pt", 0.10, 19.0, "silver"),
]


@dataclass
class Coin:
    x: float
    y: float
    r_px: float
    diameter_mm: float
    look: str
    label: str
    value: float
    confidence: float


def calibrate(img: np.ndarray, marker_mm: float | None, px_per_mm: float | None
              ) -> tuple[float, np.ndarray | None]:
    """Pixels per millimetre from an ArUco marker in-frame or a given value."""
    if px_per_mm:
        return px_per_mm, None
    if marker_mm:
        markers = detect_markers(img)
        if not markers:
            raise RuntimeError("reference marker not found; pass --px-per-mm instead")
        c = next(iter(markers.values()))
        side_px = np.mean([np.linalg.norm(c[i] - c[(i + 1) % 4]) for i in range(4)])
        return side_px / marker_mm, c
    raise ValueError("need a reference: --marker-mm or --px-per-mm")


def detect_circles(img: np.ndarray, px_per_mm: float, exclude: np.ndarray | None = None
                   ) -> np.ndarray:
    """HoughCircles restricted to plausible coin radii. Returns (N, 3) x, y, r."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (9, 9), 2)
    dmin = min(c.diameter_mm for c in COINS) * 0.8
    dmax = max(c.diameter_mm for c in COINS) * 1.2
    rmin, rmax = int(dmin * px_per_mm / 2), int(np.ceil(dmax * px_per_mm / 2))
    circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1, minDist=rmin * 1.6,
                               param1=120, param2=30, minRadius=rmin, maxRadius=rmax)
    if circles is None:
        return np.empty((0, 3))
    circles = circles.reshape(-1, 3)
    if exclude is not None:  # drop false circles on the reference marker
        keep = [cv2.pointPolygonTest(exclude.astype(np.float32), (float(x), float(y)), True) < -r * 0.5
                for x, y, r in circles]
        circles = circles[np.array(keep, bool)]
    return circles


def refine_radius(gray: np.ndarray, x: float, y: float, r: float) -> float:
    """Sub-pixel radius: strongest radial gradient along 72 rays around the Hough estimate."""
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    radii = np.linspace(0.8 * r, 1.2 * r, 41)
    best = []
    for th in np.linspace(0, 2 * np.pi, 72, endpoint=False):
        c, s = np.cos(th), np.sin(th)
        xs = np.clip((x + radii * c).astype(int), 0, gray.shape[1] - 1)
        ys = np.clip((y + radii * s).astype(int), 0, gray.shape[0] - 1)
        g = np.abs(gx[ys, xs] * c + gy[ys, xs] * s)
        best.append(radii[int(np.argmax(g))])
    return float(np.median(best))


def coin_look(img: np.ndarray, x: float, y: float, r: float) -> str:
    """Stretch goal: colour/texture check (gold vs silver vs bimetal)."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    yy, xx = np.ogrid[:img.shape[0], :img.shape[1]]
    d = np.hypot(xx - x, yy - y)
    inner = hsv[d < 0.45 * r]
    ring = hsv[(d > 0.75 * r) & (d < 0.92 * r)]

    def golden(px):
        # yellowish hue with noticeable saturation
        return float(np.mean((px[:, 0] >= 10) & (px[:, 0] <= 35) & (px[:, 1] > 70)))

    gi, gr = golden(inner), golden(ring)
    if gr > 0.5 and gi < 0.3:
        return "bimetal"
    if gi > 0.5 and gr > 0.5:
        return "gold"
    return "silver"


def classify(diam_mm: float, look: str, use_color: bool = True) -> tuple[CoinSpec | None, float]:
    """Nearest nominal diameter; colour mismatch adds a 1.5 mm penalty."""
    scores = []
    for spec in COINS:
        s = abs(diam_mm - spec.diameter_mm)
        if use_color and spec.look != look:
            s += 1.5
        scores.append(s)
    order = np.argsort(scores)
    best = COINS[order[0]]
    if abs(diam_mm - best.diameter_mm) > 2.5:
        return None, 0.0
    margin = scores[order[1]] - scores[order[0]] if len(order) > 1 else 5.0
    return best, float(min(1.0, margin / 2.0))


def count_coins(img: np.ndarray, marker_mm: float | None = None, px_per_mm: float | None = None,
                use_color: bool = True) -> tuple[list[Coin], float]:
    ppm, marker = calibrate(img, marker_mm, px_per_mm)
    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    coins = []
    for x, y, r in detect_circles(img, ppm, marker):
        r = refine_radius(gray, x, y, r)
        d = 2 * r / ppm
        look = coin_look(img, x, y, r)
        spec, conf = classify(d, look, use_color)
        coins.append(Coin(float(x), float(y), r, d, look,
                          spec.name if spec else "unknown", spec.value_egp if spec else 0.0, conf))
    return coins, ppm


def annotate(img: np.ndarray, coins: list[Coin]) -> np.ndarray:
    out = img.copy()
    colors = {"1 EGP": (0, 200, 255), "50 pt": (0, 255, 0), "25 pt": (255, 128, 0),
              "10 pt": (255, 0, 255), "unknown": (0, 0, 255)}
    for c in coins:
        col = colors.get(c.label, (255, 255, 255))
        cv2.circle(out, (int(c.x), int(c.y)), int(c.r_px), col, 2, cv2.LINE_AA)
        put_label(out, f"{c.label} {c.diameter_mm:.1f}mm", (int(c.x - c.r_px), int(c.y - c.r_px) - 4), 0.45)
    total = sum(c.value for c in coins)
    put_label(out, f"{len(coins)} coins, total {total:.2f} EGP", (10, 30), 0.8, thickness=2)
    return out


def summary(coins: list[Coin]) -> dict:
    counts = {s.name: 0 for s in COINS}
    counts["unknown"] = 0
    for c in coins:
        counts[c.label] += 1
    return {"count": len(coins), "by_denomination": counts,
            "total_egp": round(sum(c.value for c in coins), 2)}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image")
    ap.add_argument("--marker-mm", type=float, help="side length of the printed ArUco marker (4x4_50)")
    ap.add_argument("--px-per-mm", type=float, help="known scale instead of a marker")
    ap.add_argument("--no-color", action="store_true", help="size-only binning")
    ap.add_argument("-o", "--out", default="outputs/coins_annotated.jpg")
    ap.add_argument("--json", help="write per-coin results here")
    a = ap.parse_args(argv)
    img = imread(a.image)
    coins, ppm = count_coins(img, a.marker_mm, a.px_per_mm, not a.no_color)
    imwrite(a.out, annotate(img, coins))
    s = summary(coins)
    print(f"scale {ppm:.2f} px/mm  |  {s['count']} coins  |  total {s['total_egp']:.2f} EGP")
    for k, v in s["by_denomination"].items():
        if v:
            print(f"  {k:8s} x{v}")
    if a.json:
        Path(a.json).write_text(json.dumps({"summary": s, "coins": [asdict(c) for c in coins]}, indent=2))


if __name__ == "__main__":
    main()
