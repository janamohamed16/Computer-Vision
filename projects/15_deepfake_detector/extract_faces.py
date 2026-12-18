"""Build a face-crop ImageFolder dataset from real/fake videos.

Input layout (either):
    videos/real/*.mp4, videos/fake/*.mp4
    FaceForensics++:  <root>/original_sequences/youtube/c23/videos/*.mp4
                      <root>/manipulated_sequences/<Method>/c23/videos/*.mp4
Output:  out/train/{real,fake}/<video>_<frame>.jpg and out/val/...

The split is by VIDEO (and, for FF++, by source identity), never by frame:
frames of one video are near-duplicates, so a frame-level split leaks and
inflates accuracy.

    python extract_faces.py videos/ -o data/faces --every 10 --max-frames 30
    python extract_faces.py /data/FaceForensics -o data/ffpp --ffpp --compression c23
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from cvcommon.io import imwrite, read_frames
from faces import FaceDetector, crop_face

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}


def list_videos(root: Path, ffpp: bool, compression: str = "c23") -> list[tuple[Path, str, str]]:
    """(path, label, group id). Group id keeps identities together in the split."""
    out = []
    if ffpp:
        for p in sorted((root / "original_sequences" / "youtube" / compression / "videos").glob("*.mp4")):
            out.append((p, "real", p.stem))                       # e.g. 000
        for m in sorted((root / "manipulated_sequences").iterdir()):
            for p in sorted((m / compression / "videos").glob("*.mp4")):
                out.append((p, "fake", p.stem.split("_")[0]))     # 000_003 -> target id 000
    else:
        for label in ("real", "fake"):
            for p in sorted((root / label).iterdir()):
                if p.suffix.lower() in VIDEO_EXTS:
                    out.append((p, label, p.stem))
    return out


def split_groups(groups: list[str], val_frac: float, seed: int) -> set[str]:
    uniq = sorted(set(groups))
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    return set(uniq[:max(1, int(round(val_frac * len(uniq))))])


def extract(video: Path, det: FaceDetector, every: int, max_frames: int, size: int):
    n = 0
    for i, frame in enumerate(read_frames(str(video))):
        if i % every:
            continue
        boxes = det.detect(frame)
        if not boxes:
            continue
        yield i, crop_face(frame, boxes[0], size=size)
        n += 1
        if n >= max_frames:
            break


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root")
    ap.add_argument("-o", "--out", default="data/faces")
    ap.add_argument("--ffpp", action="store_true")
    ap.add_argument("--compression", default="c23")
    ap.add_argument("--every", type=int, default=10, help="take every Nth frame")
    ap.add_argument("--max-frames", type=int, default=30, help="per video")
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--yunet", help="path to YuNet .onnx (better than Haar)")
    a = ap.parse_args(argv)
    vids = list_videos(Path(a.root), a.ffpp, a.compression)
    val_groups = split_groups([g for _, _, g in vids], a.val_frac, 0)
    det = FaceDetector(a.yunet)
    counts = {}
    for path, label, group in vids:
        split = "val" if group in val_groups else "train"
        for i, crop in extract(path, det, a.every, a.max_frames, a.size):
            imwrite(Path(a.out) / split / label / f"{path.stem}_{i:05d}.jpg", crop)
            counts[(split, label)] = counts.get((split, label), 0) + 1
    for k, v in sorted(counts.items()):
        print(f"{k[0]:5s} {k[1]:4s}: {v} crops")


if __name__ == "__main__":
    main()
