"""Automated Bubble-Sheet Exam Grader (Project 5).

Pipeline: find the 4 corner markers -> homography-rectify the sheet onto the
template -> adaptive threshold -> contour detection of bubbles (snapped to the
template layout) -> filled-pixel ratio per bubble -> answer per question,
with multiple/ambiguous/blank marks flagged for manual review -> score ->
item analysis (facility and discrimination per question).

Usage:
    python grader.py scans/ --key key.txt --layout sheet.json -o outputs/
key.txt holds one letter per question, e.g. "ABDCE..." or one per line.
"""
from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # this folder, for cvcommon/

import cv2
import numpy as np

from cvcommon.geometry import order_points
from cvcommon.io import imread, imwrite, list_images
from template import LETTERS, PAGE_H, PAGE_W, Layout

FILLED = 0.45      # fill ratio above which a bubble counts as marked
FAINT = 0.15       # between FAINT and FILLED -> ambiguous (erasure, light mark)


@dataclass
class QuestionResult:
    answer: str | None             # "A".."E", None if blank/invalid
    ratios: list[float]
    flag: str | None = None        # "blank" | "multiple" | "ambiguous"


@dataclass
class SheetResult:
    student: str
    answers: list[QuestionResult]
    score: int = 0
    total: int = 0
    flagged: list[int] = field(default_factory=list)
    rectified: np.ndarray | None = None


def find_markers(img: np.ndarray) -> np.ndarray:
    """Centres of the 4 solid square corner markers (TL, TR, BR, BL)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    bw = cv2.adaptiveThreshold(cv2.GaussianBlur(gray, (5, 5), 0), 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                               cv2.THRESH_BINARY_INV, 51, 15)
    contours, _ = cv2.findContours(bw, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    h, w = gray.shape
    min_area = (0.02 * min(h, w)) ** 2
    cands = []
    for c in contours:
        a = cv2.contourArea(c)
        if a < min_area:
            continue
        approx = cv2.approxPolyDP(c, 0.06 * cv2.arcLength(c, True), True)
        x, y, bw_, bh = cv2.boundingRect(c)
        hull_a = cv2.contourArea(cv2.convexHull(c))
        if len(approx) == 4 and 0.6 < bw_ / bh < 1.6 and a / max(hull_a, 1) > 0.9:
            m = cv2.moments(c)
            cands.append((m["m10"] / m["m00"], m["m01"] / m["m00"], a))
    if len(cands) < 4:
        raise RuntimeError(f"found {len(cands)} corner markers, need 4")
    cands = np.array(cands)
    # one marker per image corner: the candidate nearest to each corner
    img_corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    chosen = []
    for ic in img_corners:
        d = np.hypot(cands[:, 0] - ic[0], cands[:, 1] - ic[1])
        chosen.append(cands[np.argmin(d), :2])
    pts = np.array(chosen, np.float32)
    if len({tuple(p) for p in pts}) < 4:
        raise RuntimeError("corner markers are ambiguous")
    return order_points(pts)


def rectify(img: np.ndarray, layout: Layout) -> np.ndarray:
    H = cv2.getPerspectiveTransform(find_markers(img), layout.marker_centres())
    return cv2.warpPerspective(img, H, (PAGE_W, PAGE_H), flags=cv2.INTER_LINEAR,
                               borderValue=(255, 255, 255))


def binarize(rect: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY) if rect.ndim == 3 else rect
    return cv2.adaptiveThreshold(cv2.GaussianBlur(gray, (5, 5), 0), 255,
                                 cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 61, 12)


def detect_bubbles(bw: np.ndarray, layout: Layout) -> np.ndarray:
    """Bubble centres from contours, snapped to the template slots.

    Contour detection corrects small residual misalignment (paper curl, an
    imperfect marker); a slot without a matching contour keeps its template
    position.
    """
    centres = layout.bubble_centres().copy()
    r = layout.bubble_r
    contours, _ = cv2.findContours(bw, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    found = []
    for c in contours:
        (x, y), rr = cv2.minEnclosingCircle(c)
        if 0.75 * r < rr < 1.3 * r:
            a = cv2.contourArea(c)
            if a > 0.5 * np.pi * rr * rr:   # round-ish (outline or filled)
                found.append((x, y))
    if not found:
        return centres
    found = np.array(found, np.float32)
    flat = centres.reshape(-1, 2)
    for k, p in enumerate(flat):
        d = np.hypot(found[:, 0] - p[0], found[:, 1] - p[1])
        j = int(np.argmin(d))
        if d[j] < 0.6 * r:
            flat[k] = found[j]
    return flat.reshape(centres.shape)


def fill_ratio(gray: np.ndarray, x: float, y: float, r: float) -> float:
    """Darkness of the bubble interior relative to the surrounding paper.

    0 = as bright as the paper, 1 = black. Using grey levels (not the binary
    image) keeps light pencil marks and erasures measurable, so they can be
    flagged instead of silently read as blank.
    """
    c = (int(round(x)), int(round(y)))
    inner = np.zeros(gray.shape, np.uint8)
    cv2.circle(inner, c, int(0.65 * r), 255, -1)
    ring = np.zeros(gray.shape, np.uint8)
    cv2.circle(ring, c, int(1.6 * r), 255, -1)
    cv2.circle(ring, c, int(1.25 * r), 0, -1)
    paper = float(np.median(gray[ring > 0]))
    ink = float(cv2.mean(gray, mask=inner)[0])
    return float(np.clip((paper - ink) / max(paper, 1.0), 0.0, 1.0))


def read_answers(rect: np.ndarray, layout: Layout) -> list[QuestionResult]:
    gray = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY) if rect.ndim == 3 else rect
    centres = detect_bubbles(binarize(rect), layout)
    out = []
    for q in range(layout.questions):
        ratios = [fill_ratio(gray, *centres[q, c], layout.bubble_r) for c in range(layout.choices)]
        marked = [c for c, v in enumerate(ratios) if v >= FILLED]
        faint = [c for c, v in enumerate(ratios) if FAINT <= v < FILLED]
        if len(marked) > 1:
            out.append(QuestionResult(None, ratios, "multiple"))
        elif len(marked) == 1 and not faint:
            out.append(QuestionResult(LETTERS[marked[0]], ratios))
        elif len(marked) == 1:
            # one clear mark plus a faint one (e.g. an erasure): keep the answer, flag it
            out.append(QuestionResult(LETTERS[marked[0]], ratios, "ambiguous"))
        elif faint:
            out.append(QuestionResult(None, ratios, "ambiguous"))
        else:
            out.append(QuestionResult(None, ratios, "blank"))
    return out


def grade_image(img: np.ndarray, key: str, layout: Layout, student: str = "") -> SheetResult:
    rect = rectify(img, layout)
    answers = read_answers(rect, layout)
    score = sum(a.answer == k for a, k in zip(answers, key))
    flagged = [i + 1 for i, a in enumerate(answers) if a.flag in ("multiple", "ambiguous")]
    return SheetResult(student, answers, int(score), len(key), flagged, rect)


def draw_result(res: SheetResult, key: str, layout: Layout) -> np.ndarray:
    out = cv2.cvtColor(res.rectified, cv2.COLOR_GRAY2BGR) if res.rectified.ndim == 2 else res.rectified.copy()
    centres = layout.bubble_centres()
    for q, a in enumerate(res.answers):
        kc = LETTERS.index(key[q])
        cv2.circle(out, tuple(centres[q, kc].astype(int)), layout.bubble_r + 4, (0, 200, 0), 2)
        if a.answer and a.answer != key[q]:
            c = LETTERS.index(a.answer)
            cv2.circle(out, tuple(centres[q, c].astype(int)), layout.bubble_r + 4, (0, 0, 255), 2)
        if a.flag in ("multiple", "ambiguous"):
            x, y = centres[q, -1]
            cv2.putText(out, "REVIEW", (int(x + 30), int(y + 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 120, 255), 2)
    cv2.putText(out, f"{res.student}  score {res.score}/{res.total}", (60, PAGE_H - 30),
                cv2.FONT_HERSHEY_DUPLEX, 1.0, (200, 0, 0), 2)
    return out


def item_analysis(results: list[SheetResult], key: str, choices: int = 5) -> list[dict]:
    """Facility (share correct) and upper-lower 27% discrimination per question."""
    n = len(results)
    correct = np.array([[a.answer == k for a, k in zip(r.answers, key)] for r in results], float)
    order = np.argsort([-r.score for r in results])
    k = max(1, int(round(0.27 * n)))
    upper, lower = correct[order[:k]], correct[order[-k:]]
    rows = []
    for q in range(len(key)):
        choice_counts = {L: sum(r.answers[q].answer == L for r in results) for L in LETTERS[:choices]}
        rows.append({"question": q + 1, "key": key[q],
                     "facility": round(float(correct[:, q].mean()), 3),
                     "discrimination": round(float(upper[:, q].mean() - lower[:, q].mean()), 3),
                     "blank": sum(r.answers[q].flag == "blank" for r in results),
                     "flagged": sum(r.answers[q].flag in ("multiple", "ambiguous") for r in results),
                     **{f"chose_{L}": v for L, v in choice_counts.items()}})
    return rows


def load_key(path: str) -> str:
    txt = Path(path).read_text().upper()
    return "".join(ch for ch in txt if ch in LETTERS)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scans", help="image or folder of photographed sheets")
    ap.add_argument("--key", required=True, help="answer key file")
    ap.add_argument("--layout", help="sheet.json written by template.py (default: 30q x 5)")
    ap.add_argument("-o", "--out", default="outputs")
    a = ap.parse_args(argv)
    layout = Layout.load(a.layout) if a.layout else Layout()
    key = load_key(a.key)
    if len(key) != layout.questions:
        sys.exit(f"key has {len(key)} answers but layout has {layout.questions} questions")
    out = Path(a.out)
    results = []
    for p in list_images(a.scans):
        try:
            res = grade_image(imread(p), key, layout, p.stem)
        except RuntimeError as e:
            print(f"{p.name}: FAILED ({e}) -> grade manually")
            continue
        results.append(res)
        imwrite(out / f"{p.stem}_graded.jpg", draw_result(res, key, layout))
        flag = f"  REVIEW q{res.flagged}" if res.flagged else ""
        print(f"{p.stem}: {res.score}/{res.total}{flag}")
    if not results:
        return
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "scores.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["student", "score", "total", "flagged_questions"] + [f"q{i + 1}" for i in range(len(key))])
        for r in results:
            w.writerow([r.student, r.score, r.total, " ".join(map(str, r.flagged))] +
                       [x.answer or (x.flag or "") for x in r.answers])
    rows = item_analysis(results, key, layout.choices)
    with open(out / "item_analysis.csv", "w", newline="") as f:
        fields = ["question", "key", "facility", "discrimination", "blank", "flagged"] + \
                 [f"chose_{L}" for L in LETTERS[:layout.choices]]
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
    print(f"-> {out / 'scores.csv'}, {out / 'item_analysis.csv'}")


if __name__ == "__main__":
    main()
