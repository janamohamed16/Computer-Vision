"""Pilgrim ID & Luggage-Tag Rectifier (Project 9).

Pipeline: card/tag quad detection -> homography rectification (as in
Project 1) -> ISP-style correction for harsh outdoor light:
    1. white balance (shades-of-grey / grey-world / white-patch)
    2. illumination flattening (divide by a large-scale illumination estimate,
       a single-scale Retinex) to remove hard sun/shadow boundaries
    3. CLAHE on the L channel for local contrast
-> optional OCR with Tesseract and character accuracy (stretch goal).

Usage:
    python rectifier.py photo.jpg -o outputs/ [--aspect 0.63] [--ocr --truth "AB123456"]
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # this folder, for cvcommon/

import cv2
import numpy as np

from cvcommon.docquad import find_page_corners, refine_corners
from cvcommon.geometry import four_point_warp, order_points
from cvcommon.io import imread, imwrite, list_images

ID1_ASPECT = 53.98 / 85.60      # ISO/IEC 7810 ID-1 card (height / width)


# ------------------------------------------------------------------ ISP stage
def white_balance(img: np.ndarray, method: str = "shades_of_gray", p: int = 6) -> np.ndarray:
    """Per-channel gains so the scene's (p-norm) average is neutral grey."""
    f = img.astype(np.float32) + 1.0
    if method == "gray_world":
        ill = f.reshape(-1, 3).mean(0)
    elif method == "white_patch":
        ill = np.percentile(f.reshape(-1, 3), 99, axis=0)
    else:  # shades of grey (Finlayson & Trezzi 2004): p=1 grey world, p=inf white patch
        ill = np.power(np.power(f.reshape(-1, 3), p).mean(0), 1.0 / p)
    gains = ill.mean() / ill
    return np.clip(f * gains, 0, 255).astype(np.uint8)


def flatten_illumination(img: np.ndarray, sigma_frac: float = 0.08) -> np.ndarray:
    """Divide the L channel by its smooth illumination estimate.

    A morphological closing first removes dark text so the estimate follows
    the *paper*; a median filter (not a Gaussian) then smooths it while
    keeping hard shadow boundaries sharp, so they divide out cleanly.
    """
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    L = lab[:, :, 0]
    k = max(15, int(0.04 * max(L.shape)) | 1)
    paper = cv2.morphologyEx(L, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    m = max(5, int(sigma_frac * max(L.shape) / 3) | 1)
    paper = cv2.medianBlur(paper, min(m, 255)).astype(np.float32)
    L = L.astype(np.float32)
    target = float(np.percentile(paper, 90))
    Lf = np.clip(L / np.maximum(paper, 1.0) * target, 0, 255)
    lab[:, :, 0] = Lf.astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def clahe(img: np.ndarray, clip: float = 2.0, tiles: int = 8) -> np.ndarray:
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clip, (tiles, tiles)).apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def isp_correct(img: np.ndarray, wb: str = "shades_of_gray") -> dict[str, np.ndarray]:
    """Run the correction stages; returns every intermediate for inspection."""
    stages = {"input": img}
    stages["white_balance"] = white_balance(img, wb)
    stages["flattened"] = flatten_illumination(stages["white_balance"])
    stages["clahe"] = clahe(stages["flattened"])
    gray = cv2.fastNlMeansDenoising(cv2.cvtColor(stages["clahe"], cv2.COLOR_BGR2GRAY), None, 12)
    block = max(15, (min(gray.shape) // 12) | 1)
    stages["binary"] = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                             cv2.THRESH_BINARY, block, 15)
    return stages


# ----------------------------------------------------------------- pipeline
@dataclass
class RectifyResult:
    corners: np.ndarray
    method: str
    rectified: np.ndarray
    stages: dict


def rectify(img: np.ndarray, aspect: float | None = ID1_ASPECT, width: int = 1000,
            corners: np.ndarray | None = None, wb: str = "shades_of_gray") -> RectifyResult:
    method = "manual"
    if corners is None:
        corners, method = find_page_corners(img)
        corners = refine_corners(img, corners)
    corners = order_points(corners)
    size = (width, int(width * aspect)) if aspect else None
    if size is not None:
        # put the long side horizontally whichever way the card was held
        tl, tr, br, bl = corners
        if np.linalg.norm(tr - tl) < np.linalg.norm(bl - tl):
            corners = np.roll(corners, -1, axis=0)
    warped, _ = four_point_warp(img, corners, size)
    return RectifyResult(corners, method, warped, isp_correct(warped, wb))


# --------------------------------------------------------------------- OCR
def levenshtein(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def char_accuracy(pred: str, truth: str) -> float:
    """1 - CER, computed on whitespace-normalised strings."""
    p, t = " ".join(pred.split()), " ".join(truth.split())
    return max(0.0, 1 - levenshtein(p, t) / max(len(t), 1))


def ocr(img: np.ndarray, lang: str = "eng") -> str | None:
    """Tesseract OCR if installed (``apt install tesseract-ocr``), else None."""
    try:
        import pytesseract
        return pytesseract.image_to_string(img, lang=lang, config="--psm 6")
    except Exception:
        return None


def text_readability(binary: np.ndarray, text_mask: np.ndarray, pad: int = 10) -> float:
    """OCR-free proxy: IoU of dark pixels vs the true text mask, inside the text block."""
    ys, xs = np.nonzero(text_mask)
    y0, y1 = max(ys.min() - pad, 0), ys.max() + pad
    x0, x1 = max(xs.min() - pad, 0), xs.max() + pad
    dark = binary[y0:y1, x0:x1] < 128
    tm = text_mask[y0:y1, x0:x1] > 0
    inter = np.logical_and(dark, tm).sum()
    union = np.logical_or(dark, tm).sum()
    return float(inter / max(union, 1))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="image or folder")
    ap.add_argument("-o", "--out", default="outputs")
    ap.add_argument("--aspect", type=float, default=ID1_ASPECT, help="height/width; 0 = from photo")
    ap.add_argument("--wb", choices=["shades_of_gray", "gray_world", "white_patch"], default="shades_of_gray")
    ap.add_argument("--ocr", action="store_true", help="run Tesseract on the result")
    ap.add_argument("--lang", default="eng", help="Tesseract languages, e.g. eng+ara")
    ap.add_argument("--truth", help="ground-truth text for character accuracy")
    a = ap.parse_args(argv)
    out = Path(a.out)
    for p in list_images(a.input):
        res = rectify(imread(p), a.aspect or None, wb=a.wb)
        for name, im in res.stages.items():
            imwrite(out / f"{p.stem}_{name}.png", im)
        print(f"{p.name}: corners via {res.method}")
        if a.ocr:
            before, after = ocr(res.stages["input"], a.lang), ocr(res.stages["clahe"], a.lang)
            if after is None:
                print("  Tesseract not available; install tesseract-ocr to enable OCR")
                continue
            print(f"  OCR after correction: {after.strip()!r}")
            if a.truth:
                print(f"  char accuracy: before {char_accuracy(before, a.truth):.3f}  "
                      f"after {char_accuracy(after, a.truth):.3f}")


if __name__ == "__main__":
    main()
