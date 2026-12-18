"""Rectify + correct synthetic ID cards shot in harsh sun; score readability."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, for cvcommon

import cv2
import numpy as np

import rectifier
from synthetic import CARD_H, CARD_W, LINES, harsh_photo

OUT = Path(__file__).parent / "outputs"


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for seed in range(3):
        photo, gt, text_mask = harsh_photo(seed)
        cv2.imwrite(str(OUT / f"card_{seed}_photo.jpg"), photo)
        res = rectifier.rectify(photo, width=CARD_W)
        err = np.abs(res.corners - gt).max()
        for name in ("input", "clahe", "binary"):
            cv2.imwrite(str(OUT / f"card_{seed}_{name}.png"), res.stages[name])
        tm = cv2.resize(text_mask, (res.rectified.shape[1], res.rectified.shape[0]))
        naive = cv2.threshold(cv2.cvtColor(res.stages["input"], cv2.COLOR_BGR2GRAY), 0, 255,
                              cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
        before = rectifier.text_readability(naive, tm)
        after = rectifier.text_readability(res.stages["binary"], tm)
        line = f"card {seed}: corner error {err:.1f}px, text IoU before {before:.2f} -> after {after:.2f}"
        text = rectifier.ocr(res.stages["clahe"])
        if text is not None:
            line += f", OCR char accuracy {rectifier.char_accuracy(text, chr(10).join(LINES)):.2f}"
        print(line)


if __name__ == "__main__":
    main()
