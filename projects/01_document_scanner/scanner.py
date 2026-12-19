"""Automatic Document & ID Scanner (Project 1).

Pipeline: Canny edges -> 4-corner page contour (fallback: Hough-line
intersections) -> homography -> warpPerspective -> adaptive threshold.

Usage:
    python scanner.py photo.jpg -o out/
    python scanner.py photos_dir/ -o out/ --pdf scans.pdf   # batch + PDF
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # this folder, for cvcommon/

import cv2
import numpy as np

from cvcommon.docquad import edge_map, find_corners_hough, find_page_corners, refine_corners  # noqa: F401
from cvcommon.geometry import four_point_warp, order_points
from cvcommon.io import imread, imwrite, list_images


@dataclass
class ScanResult:
    corners: np.ndarray      # (4, 2) corners in the original image, TL TR BR BL
    method: str              # "contour" | "hough" | "full-frame"
    warped: np.ndarray       # rectified colour page
    scan: np.ndarray         # clean black-and-white "scanned" page


def scanify(warped: np.ndarray, block: int | None = None, c: int = 10) -> np.ndarray:
    """Adaptive threshold for a crisp, evenly lit 'scanned' page."""
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    if block is None:
        block = max(11, (min(gray.shape) // 30) | 1)
    gray = cv2.bilateralFilter(gray, 7, 40, 7)
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY, block, c)


DEFAULT_MODEL = Path(__file__).resolve().parent / "outputs" / "segnet.pt"
_MODEL = {}


def learned_corners(img: np.ndarray, model_path: str | Path = DEFAULT_MODEL) -> np.ndarray | None:
    """Corners from the trained segmentation model (segnet.py), or None."""
    if not Path(model_path).exists():
        return None
    import segnet
    if model_path not in _MODEL:
        _MODEL[model_path] = segnet.load(model_path)
    return segnet.detect(_MODEL[model_path], img)


def scan(img: np.ndarray, corners: np.ndarray | None = None, aspect: float | None = None,
         detector: str = "classical", model_path: str | Path = DEFAULT_MODEL) -> ScanResult:
    """Run the full pipeline. ``corners`` skips detection (manual clicks).

    ``aspect`` (height/width) forces a known page shape, e.g. 1.414 for A4 or
    0.63 for an ID-1 card; otherwise the size is taken from the quad.
    """
    method = "manual"
    if corners is None and detector == "learned":
        corners = learned_corners(img, model_path)
        method = "learned"
    if corners is None:
        corners, method = find_page_corners(img)
        corners = refine_corners(img, corners)
    corners = order_points(corners)
    size = None
    if aspect:
        w = int(max(np.linalg.norm(corners[1] - corners[0]), np.linalg.norm(corners[2] - corners[3])))
        size = (w, int(w * aspect))
    warped, _ = four_point_warp(img, corners, size)
    return ScanResult(corners, method, warped, scanify(warped))


def draw_corners(img: np.ndarray, corners: np.ndarray) -> np.ndarray:
    out = img.copy()
    t = max(2, img.shape[1] // 300)
    cv2.polylines(out, [corners.astype(np.int32)], True, (0, 255, 0), t, cv2.LINE_AA)
    for p in corners.astype(int):
        cv2.circle(out, tuple(p), 4 * t, (0, 0, 255), -1)
    return out


def write_pdf(pages: list[np.ndarray], path: Path, searchable: bool = True) -> str:
    """Write pages to a PDF. Uses Tesseract for a text layer when available."""
    from PIL import Image
    path.parent.mkdir(parents=True, exist_ok=True)
    if searchable:
        try:
            import pytesseract
            from pypdf import PdfWriter, PdfReader  # type: ignore
            import io
            writer = PdfWriter()
            for p in pages:
                pdf = pytesseract.image_to_pdf_or_hocr(Image.fromarray(p), extension="pdf",
                                                       lang="eng+ara")
                for page in PdfReader(io.BytesIO(pdf)).pages:
                    writer.add_page(page)
            with open(path, "wb") as f:
                writer.write(f)
            return "searchable"
        except Exception:
            pass  # no tesseract / pypdf: fall back to an image-only PDF
    ims = [Image.fromarray(p).convert("RGB") for p in pages]
    ims[0].save(path, save_all=True, append_images=ims[1:], resolution=200)
    return "image-only"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="image file or folder of images")
    ap.add_argument("-o", "--out", default="outputs", help="output folder")
    ap.add_argument("--pdf", help="also write all scans into this PDF")
    ap.add_argument("--aspect", type=float, help="force page height/width (A4=1.414, ID card=0.63)")
    ap.add_argument("--color", action="store_true", help="keep colour instead of B/W scan")
    ap.add_argument("--detector", choices=["learned", "classical"], default="learned",
                    help="learned = segmentation model outputs/segnet.pt (falls back to classical if missing)")
    a = ap.parse_args(argv)
    out = Path(a.out)
    pages = []
    for p in list_images(a.input):
        res = scan(imread(p), aspect=a.aspect, detector=a.detector)
        page = res.warped if a.color else res.scan
        imwrite(out / f"{p.stem}_scan.png", page)
        imwrite(out / f"{p.stem}_corners.jpg", draw_corners(imread(p), res.corners))
        pages.append(cv2.cvtColor(page, cv2.COLOR_BGR2RGB) if page.ndim == 3 else page)
        print(f"{p.name}: corners via {res.method} -> {out / (p.stem + '_scan.png')}")
    if a.pdf and pages:
        kind = write_pdf(pages, Path(a.pdf))
        print(f"wrote {len(pages)} page(s) to {a.pdf} ({kind})")


if __name__ == "__main__":
    main()
