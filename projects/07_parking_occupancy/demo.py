"""Run the occupancy counter on a synthetic car park clip and score it."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, for cvcommon
import csv

import numpy as np

import parking
from synthetic import ROWS, make_clip

OUT = Path(__file__).parent / "outputs"


def main() -> None:
    OUT.mkdir(exist_ok=True)
    clip = OUT / "synthetic_lot.mp4"
    gt = make_clip(str(clip), empty_path=str(OUT / "empty_lot.png"))
    import cv2
    empty = cv2.imread(str(OUT / "empty_lot.png"))
    bays = []
    for prefix, quad, n in ROWS:
        bays += parking.grid_bays(quad, n, prefix)
    parking.save_bays(bays, OUT / "bays.json")
    for method in ("edge", "mog2"):
        rep = parking.run(str(clip), parking.load_bays(OUT / "bays.json"), OUT / method,
                          parking.OccupancyConfig(method=method), empty_frame=empty)
        with open(OUT / method / "occupancy_log.csv") as f:
            pred = np.array([[int(v) for v in r[1:]] for r in list(csv.reader(f))[1:]], bool)
        acc = (pred == gt).mean()
        print(f"{method}: per-bay-frame accuracy {100 * acc:.1f}%  mean occupancy "
              f"{100 * rep['mean_occupancy_rate']:.0f}% (truth {100 * gt.mean():.0f}%)")


if __name__ == "__main__":
    main()
