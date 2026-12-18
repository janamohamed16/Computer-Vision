"""Measure synthetic tomatoes and dates of known size from an angled photo."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, for cvcommon

import cv2

import sizer
from synthetic import DATE_BROWN, GREEN, TOMATO_RED, TURNING, scene

OUT = Path(__file__).parent / "outputs"

# (cx_mm, cy_mm, length_mm, width_mm, colour)
TRUTH = [(120, 40, 62, 58, TOMATO_RED), (200, 50, 55, 52, TURNING), (90, 130, 48, 46, GREEN),
         (170, 140, 40, 22, DATE_BROWN), (240, 150, 38, 21, DATE_BROWN)]


def main() -> None:
    OUT.mkdir(exist_ok=True)
    photo = scene(TRUTH)
    cv2.imwrite(str(OUT / "sample_photo.jpg"), photo)
    items, view, mask = sizer.run(photo, marker_mm=50)
    cv2.imwrite(str(OUT / "sample_measured.jpg"), sizer.annotate(view, mask, items))
    print(f"found {len(items)} items (truth {len(TRUTH)})")
    for it in sorted(items, key=lambda i: -i.length_mm):
        print(f"  {it.length_mm:5.1f} x {it.width_mm:5.1f} mm  {it.grade}")
    print("truth:", sorted([(L, W) for _, _, L, W, _ in TRUTH], reverse=True))


if __name__ == "__main__":
    main()
