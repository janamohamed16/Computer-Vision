"""Count and value a synthetic pile of Egyptian coins."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, for cvcommon
from collections import Counter

import cv2

import coins as cc
from synthetic import make_photo

OUT = Path(__file__).parent / "outputs"


def main() -> None:
    OUT.mkdir(exist_ok=True)
    pile = [(s.name, s.diameter_mm, s.look) for s in cc.COINS for _ in range(3)]
    img, truth = make_photo(pile, seed=4)
    cv2.imwrite(str(OUT / "sample_coins.jpg"), img)
    found, ppm = cc.count_coins(img, marker_mm=40)
    cv2.imwrite(str(OUT / "sample_coins_annotated.jpg"), cc.annotate(img, found))
    s = cc.summary(found)
    true_total = sum(next(c.value_egp for c in cc.COINS if c.name == n) for n in truth)
    print(f"scale {ppm:.2f} px/mm (true 8.00)")
    print(f"detected {s['count']} coins, total {s['total_egp']:.2f} EGP "
          f"(truth: {len(truth)} coins, {true_total:.2f} EGP)")
    print("detected:", dict(Counter(c.label for c in found)))
    print("truth:   ", dict(Counter(truth)))


if __name__ == "__main__":
    main()
