"""Printable bubble-sheet template and its layout (bubble centres in pixels).

    python template.py --questions 30 --choices 5 -o sheet.png

Print ``sheet.png`` at 100% scale on A4. The grader rebuilds the same layout
from the same parameters, so keep them consistent (they are also written to
``sheet.json``).
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

PAGE_W, PAGE_H = 1240, 1754          # A4 at 150 dpi
MARKER = 70                          # corner marker side (px)
MARGIN = 60
LETTERS = "ABCDEFGH"


@dataclass
class Layout:
    questions: int = 30
    choices: int = 5
    columns: int = 2
    bubble_r: int = 17
    pitch_x: int = 52
    pitch_y: int = 56
    top: int = 330

    def marker_centres(self) -> np.ndarray:
        c = MARGIN + MARKER / 2
        return np.array([[c, c], [PAGE_W - c, c], [PAGE_W - c, PAGE_H - c], [c, PAGE_H - c]], np.float32)

    def bubble_centres(self) -> np.ndarray:
        """(questions, choices, 2) array of bubble centres on the template."""
        per_col = int(np.ceil(self.questions / self.columns))
        col_w = (PAGE_W - 2 * MARGIN) / self.columns
        out = np.zeros((self.questions, self.choices, 2), np.float32)
        for q in range(self.questions):
            col, row = divmod(q, per_col)
            x0 = MARGIN + col * col_w + 150
            y = self.top + row * self.pitch_y
            for c in range(self.choices):
                out[q, c] = (x0 + c * self.pitch_x, y)
        return out

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "Layout":
        return cls(**json.loads(Path(path).read_text()))


def render(layout: Layout, title: str = "CSE381 Quiz") -> np.ndarray:
    page = np.full((PAGE_H, PAGE_W), 255, np.uint8)
    for x, y in layout.marker_centres():
        h = MARKER // 2
        cv2.rectangle(page, (int(x - h), int(y - h)), (int(x + h), int(y + h)), 0, -1)
    cv2.putText(page, title, (MARGIN + MARKER + 40, MARGIN + 50), cv2.FONT_HERSHEY_DUPLEX, 1.4, 0, 2)
    cv2.putText(page, "Name: ______________________   ID: ____________",
                (MARGIN + MARKER + 40, MARGIN + 120), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 0, 1)
    cv2.putText(page, "Fill ONE bubble completely per question with a dark pen.",
                (MARGIN + MARKER + 40, MARGIN + 165), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 80, 1)
    centres = layout.bubble_centres()
    r = layout.bubble_r
    for q in range(layout.questions):
        x, y = centres[q, 0]
        cv2.putText(page, f"{q + 1:2d}", (int(x - 85), int(y + 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.75, 0, 2)
        for c in range(layout.choices):
            cx, cy = centres[q, c]
            cv2.circle(page, (int(cx), int(cy)), r, 0, 2, cv2.LINE_AA)
            if q % int(np.ceil(layout.questions / layout.columns)) == 0:
                cv2.putText(page, LETTERS[c], (int(cx - 7), int(cy - r - 14)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, 0, 2)
    return page


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions", type=int, default=30)
    ap.add_argument("--choices", type=int, default=5)
    ap.add_argument("--columns", type=int, default=2)
    ap.add_argument("--title", default="CSE381 Quiz")
    ap.add_argument("-o", "--out", default="sheet.png")
    a = ap.parse_args(argv)
    lay = Layout(a.questions, a.choices, a.columns)
    cv2.imwrite(a.out, render(lay, a.title))
    lay.save(Path(a.out).with_suffix(".json"))
    print(f"template -> {a.out} (layout -> {Path(a.out).with_suffix('.json')})")


if __name__ == "__main__":
    main()
