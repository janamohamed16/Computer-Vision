"""Render a day and a night synthetic clip, run the detector, report robustness."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, for cvcommon
import json

import numpy as np

import lanes
from cvcommon.io import read_frames
from synthetic import make_clip

OUT = Path(__file__).parent / "outputs"


def main() -> None:
    OUT.mkdir(exist_ok=True)
    reports = []
    for name, night in (("day", False), ("night", True)):
        clip = OUT / f"synthetic_{name}.mp4"
        gt = make_clip(str(clip), night=night, seed=1 if night else 0)
        rep = lanes.run_video(str(clip), str(OUT / f"synthetic_{name}_lanes.mp4"))
        # offset accuracy vs ground truth
        det = lanes.LaneDetector()
        errs = []
        for frame, true_off in zip(read_frames(str(clip)), gt):
            r = det.process(frame)
            if r.offset_m is not None:
                errs.append(abs(r.offset_m - true_off))
        rep["mean_offset_error_m"] = float(np.mean(errs)) if errs else None
        reports.append(rep)
        print(f"{name}: both lanes {100 * rep['both_lanes_rate']:.0f}% of frames, "
              f"mean offset error {rep['mean_offset_error_m']:.2f} m, "
              f"departure frames {rep['departure_frames']}")
    (OUT / "robustness_report.json").write_text(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
