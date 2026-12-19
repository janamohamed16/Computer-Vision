"""Download ShanghaiTech (Part A + B) and the Mall video dataset.

    python get_data.py         # -> data/ShanghaiTech/part_{A,B}/{train,test}_data/  data/mall/

Sources (both academic datasets; check their terms before redistributing):
  * ShanghaiTech crowd counting (Zhang et al., CVPR 2016, MCNN paper):
    Part A 482 dense internet photos (33-3139 people), Part B 716 street photos
    from elevated cameras in Shanghai (9-578 people); every head annotated with
    a point. Standard splits: A 300/182, B 400/316 (train/test).
  * Mall (Chen et al., BMVC 2012): 2,000 consecutive frames from one fixed,
    elevated surveillance camera in a shopping mall, 13-53 people per frame,
    every head annotated, plus a perspective map (pixels per metre) and ROI.
    Used here for the video / rate-of-increase part.
Copy used: Hugging Face ``Bach8/crowd-counting-mixed-dataset`` (raw folders).
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = "Bach8/crowd-counting-mixed-dataset"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(HERE / "data"))
    a = ap.parse_args(argv)
    from huggingface_hub import snapshot_download
    out = Path(a.out)
    d = Path(snapshot_download(REPO, repo_type="dataset", local_dir=out / "download", max_workers=8,
                               allow_patterns=["data/raw/ShanghaiTech/part_*/*/images/*",
                                               "data/raw/ShanghaiTech/part_*/*/ground-truth/*",
                                               "data/raw/Mall/mall_dataset/*",
                                               "data/raw/Mall/mall_dataset/frames/*.jpg"]))
    for src, dst in ((d / "data/raw/ShanghaiTech", out / "ShanghaiTech"), (d / "data/raw/Mall/mall_dataset", out / "mall")):
        if not dst.exists():
            dst.symlink_to(src.resolve(), target_is_directory=True)
    import density as dn
    for part in ("part_A", "part_B"):
        for split in ("train_data", "test_data"):
            s = dn.load_shanghaitech(out / "ShanghaiTech", part, split)
            c = [len(x.points) for x in s]
            print(f"ShanghaiTech {part} {split}: {len(s)} images, {min(c)}-{max(c)} people (mean {sum(c) / len(c):.0f})")
    print(f"Mall: {len(list((out / 'mall' / 'frames').glob('*.jpg')))} frames")


if __name__ == "__main__":
    main()
