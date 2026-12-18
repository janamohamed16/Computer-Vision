"""Simulate a class of 12 students, grade their photographed sheets."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, for cvcommon

import cv2
import numpy as np

import grader
from synthetic import fill, photograph
from template import LETTERS, Layout, render

OUT = Path(__file__).parent / "outputs"


def main() -> None:
    (OUT / "scans").mkdir(parents=True, exist_ok=True)
    layout = Layout()
    rng = np.random.default_rng(0)
    key = "".join(rng.choice(list(LETTERS[:layout.choices]), layout.questions))
    (OUT / "key.txt").write_text(key)
    cv2.imwrite(str(OUT / "blank_sheet.png"), render(layout))
    layout.save(OUT / "blank_sheet.json")
    truth = {}
    for s in range(12):
        skill = rng.uniform(0.4, 0.95)
        ans = [k if rng.random() < skill else str(rng.choice(list(LETTERS[:layout.choices])))
               for k in key]
        ans[int(rng.integers(0, layout.questions))] = None                  # one blank
        extra = {3: "A"} if s == 5 else None                               # a double mark
        faint = {7: "B"} if s == 8 else None                               # an erasure
        page = fill(layout, ans, rng, faint=faint, extra=extra)
        cv2.imwrite(str(OUT / "scans" / f"student_{s:02d}.jpg"), photograph(page, seed=s))
        truth[f"student_{s:02d}"] = ans
    grader.main([str(OUT / "scans"), "--key", str(OUT / "key.txt"), "--layout",
                 str(OUT / "blank_sheet.json"), "-o", str(OUT)])
    # accuracy of reading vs what was actually filled
    ok = tot = 0
    for p in sorted((OUT / "scans").glob("*.jpg")):
        res = grader.grade_image(cv2.imread(str(p)), key, layout, p.stem)
        for q, a in enumerate(res.answers):
            if a.flag in ("multiple", "ambiguous"):
                continue
            tot += 1
            ok += a.answer == truth[p.stem][q]
    print(f"bubble reading accuracy on unflagged questions: {ok}/{tot}")


if __name__ == "__main__":
    main()
