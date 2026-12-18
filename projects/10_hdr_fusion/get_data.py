"""Download real phone exposure brackets (MEFLUT test set).

    python get_data.py               # -> data/meflut/<id>/{0..5}.jpg  (resized, ~150 MB)

MEFLUT (Jiang et al., ICCV 2023; Hugging Face ``peterJing/MEFLUT``): exposure
brackets shot with phones, 1 EV apart, hand-held, 4000x3000. The test set has
155 scenes, mostly 6 frames each (0.jpg brightest ... 5.jpg darkest). We keep
the frames resized to 1200 px on the long side, which is plenty for the
evaluation and keeps the merge fast on a CPU.
"""
import argparse
import zipfile
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-o", "--out", default=str(HERE / "data" / "meflut"))
    ap.add_argument("--zip", help="test.zip if already downloaded")
    ap.add_argument("--side", type=int, default=1200)
    a = ap.parse_args(argv)
    zpath = a.zip
    if zpath is None:
        from huggingface_hub import hf_hub_download
        zpath = hf_hub_download("peterJing/MEFLUT", "test.zip", repo_type="dataset", local_dir=Path(a.out).parent / "download")
    z = zipfile.ZipFile(zpath)
    out = Path(a.out)
    n = 0
    for name in z.namelist():
        p = Path(name)
        if len(p.parts) == 3 and p.parts[0] == "test" and p.suffix == ".jpg":
            dst = out / p.parts[1] / p.name
            if dst.exists():
                continue
            img = cv2.imdecode(np.frombuffer(z.read(name), np.uint8), cv2.IMREAD_COLOR)
            f = a.side / max(img.shape[:2])
            img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
            dst.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(dst), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            n += 1
    print(n, "frames written;", len(list(out.iterdir())), "scenes in", out)


if __name__ == "__main__":
    main()
