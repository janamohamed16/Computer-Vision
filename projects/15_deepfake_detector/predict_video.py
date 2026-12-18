"""Frame-level then video-level (majority vote) deepfake prediction,
with Grad-CAM / occlusion maps showing WHERE the evidence is (stretch goal).

    python predict_video.py clip.mp4 --model runs/ffpp/model.pt -o outputs/clip
    python predict_video.py videos/ --model ... --labels   # folder of real/ fake/ -> video accuracy
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2
import numpy as np
import torch

from cvcommon import dl
from cvcommon.io import imwrite, read_frames
from faces import FaceDetector, centre_crop, crop_face


@dataclass
class VideoVerdict:
    video: str
    frames_scored: int
    fake_votes: int
    mean_fake_prob: float
    verdict: str              # majority vote over frames
    verdict_mean: str         # threshold on the mean probability


class Detector:
    def __init__(self, model_path: str | Path, yunet: str | None = None, detect_faces: bool = True):
        self.model, self.meta = dl.load_checkpoint(model_path)
        self.fake_idx = self.meta["class_names"].index("fake")
        self.faces = FaceDetector(yunet) if detect_faces else None

    def crop(self, frame: np.ndarray) -> np.ndarray | None:
        if self.faces is None:
            return centre_crop(frame, self.meta["img_size"])
        boxes = self.faces.detect(frame)
        return crop_face(frame, boxes[0], size=self.meta["img_size"]) if boxes else None

    @torch.no_grad()
    def fake_prob(self, crop: np.ndarray) -> float:
        x = dl.bgr_to_tensor(crop, self.meta["img_size"])
        return float(torch.softmax(self.model(x), 1)[0, self.fake_idx])

    def explain(self, crop: np.ndarray, method: str = "gradcam") -> np.ndarray:
        x = dl.bgr_to_tensor(crop, self.meta["img_size"])
        heat = (dl.grad_cam(self.model, x, self.fake_idx) if method == "gradcam"
                else dl.occlusion_map(self.model, x, self.fake_idx, patch=self.meta["img_size"] // 7,
                                      stride=self.meta["img_size"] // 14))
        return dl.overlay_heatmap(cv2.resize(crop, (x.shape[3], x.shape[2])), heat)

    def video(self, path: str | Path, every: int = 5, max_frames: int = 60, threshold: float = 0.5,
              explain_dir: Path | None = None) -> VideoVerdict:
        probs, crops = [], []
        for i, frame in enumerate(read_frames(str(path))):
            if i % every:
                continue
            c = self.crop(frame)
            if c is None:
                continue
            probs.append(self.fake_prob(c))
            crops.append(c)
            if len(probs) >= max_frames:
                break
        votes = int(sum(p >= threshold for p in probs))
        mean = float(np.mean(probs)) if probs else float("nan")
        v = VideoVerdict(str(path), len(probs), votes, mean,
                         "fake" if probs and votes > len(probs) / 2 else "real",
                         "fake" if probs and mean >= threshold else "real")
        if explain_dir is not None and crops:
            k = int(np.argmax(probs))      # most suspicious frame
            imwrite(explain_dir / f"{Path(path).stem}_gradcam.jpg", self.explain(crops[k], "gradcam"))
            imwrite(explain_dir / f"{Path(path).stem}_occlusion.jpg", self.explain(crops[k], "occlusion"))
        return v


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="video file, or folder (with real/ and fake/ when --labels)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--labels", action="store_true", help="input has real/ and fake/ sub-folders")
    ap.add_argument("--no-detect", action="store_true", help="use the centre crop instead of a face detector")
    ap.add_argument("--yunet")
    ap.add_argument("--every", type=int, default=5)
    ap.add_argument("-o", "--out", default="outputs/predictions")
    a = ap.parse_args(argv)
    det = Detector(a.model, a.yunet, not a.no_detect)
    out = Path(a.out)
    inp = Path(a.input)
    if inp.is_file():
        v = det.video(inp, a.every, explain_dir=out)
        print(json.dumps(asdict(v), indent=2))
        return
    results = []
    for label in (("real", "fake") if a.labels else ("",)):
        for p in sorted((inp / label).glob("*")):
            if p.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}:
                v = det.video(p, a.every, explain_dir=out)
                results.append((label, v))
                print(f"{p.name}: {v.verdict} ({v.fake_votes}/{v.frames_scored} fake frames, mean p={v.mean_fake_prob:.2f})")
    if a.labels and results:
        acc = np.mean([lab == v.verdict for lab, v in results])
        print(f"video-level accuracy (majority vote): {acc:.3f} on {len(results)} videos")
    (out / "predictions.json").parent.mkdir(parents=True, exist_ok=True)
    (out / "predictions.json").write_text(json.dumps([{"label": l, **asdict(v)} for l, v in results], indent=2))


if __name__ == "__main__":
    main()
