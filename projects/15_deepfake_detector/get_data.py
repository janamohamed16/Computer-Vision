"""Download a FaceForensics++ (c23) subset and build face crops + an identity-safe split.

    python get_data.py                      # -> data/faces/<method>/<video>_<k>.jpg + data/split.csv
    python get_data.py --ids 400 --frames 10

Data: FaceForensics++ (Rossler et al., ICCV 2019), compression c23 ("high
quality", what most papers report). Original YouTube videos 000-999 plus four
manipulation methods applied to them: Deepfakes and FaceSwap (identity swap),
Face2Face and NeuralTextures (expression re-enactment). A fake ``AAA_BBB.mp4``
is target video AAA with the face/expressions of source video BBB.

**Access terms**: FaceForensics++ is released for research under the terms in
its official repository (an access request form). This script reads a mirror
on Hugging Face for convenience; if you use the data for anything you publish,
request access officially and accept the terms first. Only scripts and
derived results are kept in this repo, no videos.

Split (by IDENTITY, never by frame): target ids 0..N-1 are split 70/15/15 by
id. A fake goes to its target's split and is dropped if its SOURCE identity
belongs to a different split, so no face appears in two splits.
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # this folder, for cvcommon/

import cv2
import numpy as np

from cvcommon.transfer import write_split

HERE = Path(__file__).resolve().parent
REPO = "gonnerthetooner/FaceForensics"
ROOT = "faceforensics_c23/FaceForensics++_C23"
METHODS = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]


def split_of(i: int, n: int) -> str:
    return "train" if i < 0.7 * n else "val" if i < 0.85 * n else "test"


def extract(job) -> list[dict]:
    """Evenly spaced frames -> largest face (Haar) -> 1.3x square crop, 224 px."""
    from faces import FaceDetector, crop_face
    path, method, label, split, out_dir, n_frames = job
    det = FaceDetector(min_size=40)
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 300
    want = np.linspace(0, total - 1, n_frames + 2)[1:-1].astype(int)
    rows, last, k = [], None, 0
    for fi in want:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
        ok, img = cap.read()
        if not ok:
            continue
        small = cv2.resize(img, None, fx=0.5, fy=0.5)
        boxes = det.detect(small)
        if boxes:
            last = tuple(int(v * 2) for v in boxes[0])
        if last is None:
            continue
        dst = Path(out_dir) / method / f"{Path(path).stem}_{k:02d}.jpg"
        dst.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(dst), crop_face(img, last, margin=0.15, size=224), [cv2.IMWRITE_JPEG_QUALITY, 95])
        rows.append({"path": str(dst), "label": label, "method": method, "video": f"{method}/{Path(path).stem}",
                     "split": split})
        k += 1
    return rows


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(HERE / "data"))
    ap.add_argument("--ids", type=int, default=400, help="use target videos 000..ids-1")
    ap.add_argument("--frames", type=int, default=10, help="frames per video")
    ap.add_argument("--videos", default=None, help="local folder with original/ and <Method>/ (skip download)")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if a.videos:
        vroot = Path(a.videos)
    else:
        from huggingface_hub import snapshot_download
        pats = [f"{ROOT}/original/{i:03d}.mp4" for i in range(a.ids)]
        pats += [f"{ROOT}/{m}/{i:03d}_*.mp4" for m in METHODS for i in range(a.ids)]
        vroot = Path(snapshot_download(REPO, repo_type="dataset", local_dir=out / "download",
                                       allow_patterns=pats, max_workers=8)) / ROOT
    jobs = []
    for i in range(a.ids):
        jobs.append((vroot / "original" / f"{i:03d}.mp4", "original", "real", split_of(i, a.ids), out / "faces", a.frames))
    dropped = 0
    for m in METHODS:
        for p in sorted((vroot / m).glob("*.mp4")):
            t, s = (int(x) for x in p.stem.split("_"))
            if t >= a.ids:
                continue
            if s < a.ids and split_of(s, a.ids) != split_of(t, a.ids):
                dropped += 1
                continue
            jobs.append((p, m, "fake", split_of(t, a.ids), out / "faces", a.frames))
    jobs = [j for j in jobs if Path(j[0]).exists()]
    with ProcessPoolExecutor(4) as ex:
        rows = [r for rs in ex.map(extract, jobs, chunksize=4) for r in rs]
    write_split(rows, out / "split.csv", root=out)
    from collections import Counter
    c = Counter((r["split"], r["method"]) for r in rows)
    v = Counter((r["split"], r["method"]) for r in {(r["split"], r["method"], r["video"]): r for r in rows}.values())
    print(f"{len(jobs)} videos ({dropped} fakes dropped: source identity in another split), {len(rows)} face crops")
    for s in ("train", "val", "test"):
        print(f"  {s:5s} " + "  ".join(f"{m}: {v[(s, m)]} videos/{c[(s, m)]} crops" for m in ["original"] + METHODS))


if __name__ == "__main__":
    main()
