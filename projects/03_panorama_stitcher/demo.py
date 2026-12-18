"""Stitch a shuffled 4-photo synthetic sweep (tests automatic ordering)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, for cvcommon

import cv2
import numpy as np

import stitch
from synthetic import scene, views

OUT = Path(__file__).parent / "outputs"


def main() -> None:
    OUT.mkdir(exist_ok=True)
    vs = views(scene(), n=4)
    perm = np.random.default_rng(7).permutation(len(vs))      # shuffle the inputs
    shuffled = [vs[k] for k in perm]
    for k, v in enumerate(shuffled):
        cv2.imwrite(str(OUT / f"input_{k}.jpg"), v)
    for blend in ("feather", "multiband"):
        res = stitch.stitch(shuffled, "sift", blend)
        cv2.imwrite(str(OUT / f"panorama_{blend}.jpg"), res.panorama)
        true_order = [int(np.where(perm == i)[0][0]) for i in range(len(vs))]
        print(f"{blend}: {res.panorama.shape[1]}x{res.panorama.shape[0]}, "
              f"detected order {res.order}, true order {true_order} (or reversed)")


if __name__ == "__main__":
    main()
