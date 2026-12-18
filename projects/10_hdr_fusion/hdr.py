"""Multi-Exposure HDR Fusion for Harsh Desert Lighting (Project 10).

Pipeline: load a 3-5 exposure bracket (+ exposure times from EXIF or the
command line) -> align (median threshold bitmaps) -> linearize (inverse sRGB
gamma, or a Debevec-calibrated camera response) -> weighted radiance merge
(hat weights, so clipped and noisy pixels count least) -> optional ghost
removal (stretch goal) -> tone mapping back to 8-bit (global Reinhard, and local Durand-Dorsey
bilateral base/detail, which keeps detail in both sun and shadow).
Exposure fusion (Mertens) is produced alongside for comparison.

Usage:
    python hdr.py bracket/*.jpg -o outputs/                 # times from EXIF
    python hdr.py a.jpg b.jpg c.jpg --times 1/1000 1/250 1/60 --deghost
"""
from __future__ import annotations

import argparse
import sys
import warnings
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # this folder, for cvcommon/

import cv2
import numpy as np

from cvcommon.io import imread, imwrite


# ------------------------------------------------------------------ inputs
def exif_exposure_time(path: str | Path) -> float | None:
    try:
        from PIL import Image
        exif = Image.open(path).getexif()
        v = exif.get_ifd(0x8769).get(33434) or exif.get(33434)   # ExposureTime
        return float(v) if v else None
    except Exception:
        return None


def parse_time(s: str) -> float:
    return float(Fraction(s))


def align(images: list[np.ndarray]) -> list[np.ndarray]:
    """Hand-held brackets: translation alignment with Ward's MTB algorithm."""
    out = [im.copy() for im in images]
    cv2.createAlignMTB().process(images, out)
    return out


# ------------------------------------------------------------- linearization
def srgb_to_linear(img8: np.ndarray) -> np.ndarray:
    x = img8.astype(np.float32) / 255.0
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0, 1)
    y = np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)
    return (y * 255 + 0.5).astype(np.uint8)


def calibrate_response(images: list[np.ndarray], times: np.ndarray) -> np.ndarray:
    """Debevec & Malik camera response curve (256x1x3), normalised to max 1."""
    crf = cv2.createCalibrateDebevec().process(images, times.astype(np.float32))
    return crf / crf.max()


def linearize(img8: np.ndarray, crf: np.ndarray | None = None) -> np.ndarray:
    if crf is None:
        return srgb_to_linear(img8)
    out = np.empty(img8.shape, np.float32)
    for c in range(3):
        out[..., c] = crf[:, 0, c][img8[..., c]]
    return out


# ------------------------------------------------------------------- merge
def hat_weight(img8: np.ndarray, low: int = 5, high: int = 250) -> np.ndarray:
    """Triangle weight on pixel value, zero near black (noise) and white (clipping)."""
    z = img8.astype(np.float32)
    w = np.minimum(z - low, high - z) / ((high - low) / 2)
    return np.clip(w, 0, 1)


def ghost_masks(lin: list[np.ndarray], times: np.ndarray, weights: list[np.ndarray],
                thresh: float = 0.25, min_w: float = 0.05) -> list[np.ndarray]:
    """Down-weight pixels where an exposure disagrees with the consensus.

    Every well-exposed sample predicts the same scene radiance. The per-pixel
    median of those predictions is robust to one exposure seeing something
    that moved; samples deviating from it by more than ``thresh`` (relative)
    are masked out, with a small dilation and feathering around them.
    """
    E = np.stack([L.mean(2) / t for L, t in zip(lin, times)])            # (K, H, W)
    valid = np.stack([w.min(2) > min_w for w in weights])
    Em = np.where(valid, E, np.nan)
    with warnings.catch_warnings():   # all-NaN pixels (nothing well exposed) are expected
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(Em, axis=0)
    enough = valid.sum(0) >= 2
    masks = []
    for k in range(len(lin)):
        rel = np.abs(E[k] - med) / (np.abs(med) + 1e-4)
        bad = (valid[k] & enough & (rel > thresh)).astype(np.uint8)
        bad = cv2.morphologyEx(bad, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        bad = cv2.dilate(bad, np.ones((21, 21), np.uint8))
        masks.append(1.0 - cv2.GaussianBlur(bad.astype(np.float32), (0, 0), 3).clip(0, 1))
    return masks


def merge_radiance(images: list[np.ndarray], times: np.ndarray, crf: np.ndarray | None = None,
                   deghost: bool = False) -> np.ndarray:
    """Weighted HDR merge: E = sum_k w_k * lin_k / t_k / sum_k w_k."""
    times = np.asarray(times, np.float64)
    lin = [linearize(im, crf) for im in images]
    weights = [hat_weight(im) for im in images]
    if deghost:
        gm = ghost_masks(lin, times, weights)
        weights = [w * g[..., None] for w, g in zip(weights, gm)]
    num = np.zeros(images[0].shape, np.float64)
    den = np.zeros(images[0].shape, np.float64)
    for L, w, t in zip(lin, weights, times):
        num += w * L / t
        den += w
    E = num / np.maximum(den, 1e-8)
    # pixels with no well-exposed sample: clipped everywhere -> shortest exposure,
    # black everywhere -> longest exposure
    none = den < 1e-6
    if none.any():
        short, long_ = int(np.argmin(times)), int(np.argmax(times))
        bright = images[short].astype(np.float32) > 128
        fallback = np.where(bright, lin[short] / times[short], lin[long_] / times[long_])
        E[none] = fallback[none]
    return E.astype(np.float32)


# --------------------------------------------------------------- tone map
def luminance(rgb_lin: np.ndarray) -> np.ndarray:
    b, g, r = rgb_lin[..., 0], rgb_lin[..., 1], rgb_lin[..., 2]   # OpenCV is BGR
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def reinhard(E: np.ndarray, key: float = 0.18, white: float | None = None,
             saturation: float = 0.8) -> np.ndarray:
    """Reinhard et al. 2002 global operator with burn-out white point."""
    L = luminance(E) + 1e-8
    L_avg = np.exp(np.mean(np.log(L)))
    Lm = key * L / L_avg
    Lw = white if white is not None else float(np.percentile(Lm, 99.5))
    Ld = Lm * (1 + Lm / Lw ** 2) / (1 + Lm)
    out = (E / L[..., None]) ** saturation * Ld[..., None]
    return linear_to_srgb(out)


def durand(E: np.ndarray, contrast: float = 60.0, saturation: float = 0.8,
           sigma_space: float = 0.02, sigma_range: float = 0.4) -> np.ndarray:
    """Durand & Dorsey 2002 local tone mapping.

    Split log-luminance into a base layer (edge-preserving bilateral filter)
    and a detail layer; compress only the base. Large-scale contrast (sun vs
    doorway) shrinks while local detail on both sides is kept, which a global
    curve such as Reinhard's cannot do.
    """
    L = luminance(E) + 1e-6
    logL = np.log10(L).astype(np.float32)
    d = max(5, int(sigma_space * max(L.shape)))
    base = cv2.bilateralFilter(logL, -1, sigma_range, d)
    detail = logL - base
    lo, hi = np.percentile(base, 0.5), np.percentile(base, 99.5)
    scale = np.log10(contrast) / max(hi - lo, 1e-6)
    log_out = (base - hi) * scale + detail
    Ld = np.power(10.0, log_out)
    out = (E / L[..., None]) ** saturation * Ld[..., None]
    return linear_to_srgb(out * 0.9)


def mertens(images: list[np.ndarray]) -> np.ndarray:
    fused = cv2.createMergeMertens().process(images)
    return np.clip(fused * 255, 0, 255).astype(np.uint8)


def clipped_fraction(img8: np.ndarray) -> tuple[float, float]:
    """(share of pixels blown out, share crushed to black)."""
    g = cv2.cvtColor(img8, cv2.COLOR_BGR2GRAY)
    return float((g >= 250).mean()), float((g <= 5).mean())


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+")
    ap.add_argument("--times", nargs="+", help="exposure times, e.g. 1/1000 1/250 1/60")
    ap.add_argument("--calibrate", action="store_true", help="estimate camera response (Debevec)")
    ap.add_argument("--deghost", action="store_true")
    ap.add_argument("--no-align", action="store_true")
    ap.add_argument("-o", "--out", default="outputs")
    a = ap.parse_args(argv)
    imgs = [imread(p) for p in a.images]
    if a.times:
        times = np.array([parse_time(t) for t in a.times])
    else:
        t = [exif_exposure_time(p) for p in a.images]
        if any(v is None for v in t):
            sys.exit("no EXIF exposure time; pass --times")
        times = np.array(t)
    if len(times) != len(imgs):
        sys.exit("need one exposure time per image")
    if not a.no_align:
        imgs = align(imgs)
    crf = calibrate_response(imgs, times) if a.calibrate else None
    E = merge_radiance(imgs, times, crf, a.deghost)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "radiance.hdr"), E)
    imwrite(out / "hdr_reinhard.jpg", reinhard(E))
    imwrite(out / "hdr_durand.jpg", durand(E))
    imwrite(out / "exposure_fusion_mertens.jpg", mertens(imgs))
    mid = imgs[int(np.argsort(times)[len(times) // 2])]
    for name, im in (("middle exposure", mid), ("HDR (Durand)", durand(E))):
        hi, lo = clipped_fraction(im)
        print(f"{name:16s}: {100 * hi:5.1f}% blown out, {100 * lo:5.1f}% crushed")
    print(f"dynamic range of merged radiance: {np.log2(np.percentile(E, 99.9) / max(np.percentile(E, 0.1), 1e-6)):.1f} stops")


if __name__ == "__main__":
    main()
