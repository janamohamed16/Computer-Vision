"""Convert public Arabic character datasets into an ImageFolder tree.

AHCD (Arabic Handwritten Characters Dataset, Kaggle "mloey1/ahcd1"):
    csvTrainImages 13440x1024.csv, csvTrainLabel 13440x1.csv,
    csvTestImages 3360x1024.csv,  csvTestLabel 3360x1.csv
Each row is a 32x32 image stored column-major (so it must be transposed),
labels 1..28 in the alphabet order below.

Hijja (Kaggle) ships CSVs in the same 32x32 / 1024-column layout; pass
``--labels-start 1`` or ``0`` to match its label convention.

    python data.py ahcd /path/to/ahcd_csvs -o data/ahcd
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

LETTERS = "ابتثجحخدذرزسشصضطظعغفقكلمنهوي"
NAMES = ["alef", "beh", "teh", "theh", "jeem", "hah", "khah", "dal", "thal", "reh", "zain", "seen",
         "sheen", "sad", "dad", "tah", "zah", "ain", "ghain", "feh", "qaf", "kaf", "lam", "meem",
         "noon", "heh", "waw", "yeh"]
# class folder names sort alphabetically in ImageFolder, so prefix with the index
FOLDERS = [f"{i:02d}_{n}" for i, n in enumerate(NAMES)]


def folder_to_letter(folder: str) -> str:
    if folder.endswith("hamza"):
        return "ء"
    return LETTERS[int(folder.split("_")[0])]


def export_csv(images_csv: Path, labels_csv: Path, out: Path, split: str, labels_start: int = 1,
               transpose: bool = True) -> int:
    X = np.loadtxt(images_csv, delimiter=",", dtype=np.uint8)
    y = np.loadtxt(labels_csv, delimiter=",", dtype=np.int64).ravel() - labels_start
    for k, (row, lab) in enumerate(zip(X, y)):
        img = row.reshape(32, 32)
        if transpose:
            img = img.T
        d = out / split / FOLDERS[int(lab)]
        d.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(d / f"{k:05d}.png"), img)
    return len(y)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", choices=["ahcd", "hijja"])
    ap.add_argument("src", help="folder with the CSV files")
    ap.add_argument("-o", "--out", default="data/ahcd")
    ap.add_argument("--labels-start", type=int, default=1)
    a = ap.parse_args(argv)
    src, out = Path(a.src), Path(a.out)
    files = {p.name.lower(): p for p in src.glob("*.csv")}

    def find(*keys):
        for name, p in files.items():
            if all(k in name for k in keys):
                return p
        raise FileNotFoundError(f"no CSV matching {keys} in {src}")

    n_tr = export_csv(find("train", "image"), find("train", "label"), out, "train", a.labels_start)
    # the official test split becomes our validation split (keep a held-out test if you tune a lot)
    n_te = export_csv(find("test", "image"), find("test", "label"), out, "val", a.labels_start)
    print(f"{n_tr} train / {n_te} val images -> {out}")


if __name__ == "__main__":
    main()
