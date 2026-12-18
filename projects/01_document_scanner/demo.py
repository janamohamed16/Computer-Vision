"""Generate a few synthetic page photos, scan them, and write a PDF.

    python demo.py            # results in ./outputs/
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, for cvcommon

import cv2
import numpy as np

import scanner
from synthetic import make_page, photograph

OUT = Path(__file__).parent / "outputs"


def main() -> None:
    OUT.mkdir(exist_ok=True)
    pages = []
    for i in range(3):
        photo, gt = photograph(make_page(rng=np.random.default_rng(i)), seed=i)
        cv2.imwrite(str(OUT / f"sample_{i}_photo.jpg"), photo)
        res = scanner.scan(photo)
        err = np.abs(res.corners - gt).max()
        print(f"sample {i}: method={res.method}  max corner error={err:.1f}px")
        cv2.imwrite(str(OUT / f"sample_{i}_corners.jpg"), scanner.draw_corners(photo, res.corners))
        cv2.imwrite(str(OUT / f"sample_{i}_scan.png"), res.scan)
        pages.append(res.scan)
    kind = scanner.write_pdf(pages, OUT / "scans.pdf")
    print(f"PDF ({kind}) -> {OUT / 'scans.pdf'}")


if __name__ == "__main__":
    main()
