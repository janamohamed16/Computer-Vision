"""Smoke run: synthetic face crops -> train -> video-level verdicts + Grad-CAM."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, for cvcommon
import shutil

import numpy as np

from cvcommon import dl
from predict_video import Detector
from synthetic import make_dataset, make_videos

OUT = Path(__file__).parent / "outputs"


def main() -> None:
    for d in ("crops", "videos"):
        if (OUT / d).exists():
            shutil.rmtree(OUT / d)
    make_dataset(OUT / "crops", per_class=150)
    make_videos(OUT / "videos")
    dl.run_training(OUT / "crops", OUT / "run", arch="smallcnn", epochs=15, img_size=96, batch_size=32,
                    pretrained=False, freeze=False, lr=2e-3, balance="loss")
    det = Detector(OUT / "run" / "model.pt", detect_faces=False)
    hits = []
    for label in ("real", "fake"):
        for p in sorted((OUT / "videos" / label).glob("*.mp4")):
            v = det.video(p, every=2, explain_dir=OUT / "explain")
            hits.append(v.verdict == label)
            print(f"{p.name}: {v.verdict} ({v.fake_votes}/{v.frames_scored} frames, mean p_fake {v.mean_fake_prob:.2f})")
    print(f"video-level accuracy: {np.mean(hits):.2f}  (Grad-CAM / occlusion maps in {OUT / 'explain'})")


if __name__ == "__main__":
    main()
