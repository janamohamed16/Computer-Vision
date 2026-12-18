"""Prepare public medical-imaging datasets as binary ImageFolder trees.

APTOS 2019 Blindness Detection (Kaggle): train.csv (id_code, diagnosis 0-4)
+ train_images/<id_code>.png. Grade 0 = normal, 1-4 = abnormal (referable
or not). The grade is kept in manifest.csv for stratified reporting.

    python data.py aptos /data/aptos2019 -o data/aptos --size 384 [--ben-graham]

Chest X-ray pneumonia (Kaggle "paultimothymooney/chest-xray-pneumonia") is
already an ImageFolder (chest_xray/train/{NORMAL,PNEUMONIA}); its official
val split has only 16 images, so train with ``--val-dir chest_xray/test``
in train.py or let it split train/ for you.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np


def crop_fundus(img: np.ndarray, tol: int = 7) -> np.ndarray:
    """Remove the black border around a fundus photo."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    m = gray > tol
    if not m.any():
        return img
    ys, xs = np.nonzero(m)
    return img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def ben_graham(img: np.ndarray, sigma_frac: float = 0.03) -> np.ndarray:
    """Subtract local average colour (Kaggle DR 2015 winner's preprocessing):
    equalises illumination across cameras and makes lesions pop."""
    s = sigma_frac * img.shape[1]
    out = cv2.addWeighted(img, 4, cv2.GaussianBlur(img, (0, 0), s), -4, 128)
    mask = np.zeros(img.shape[:2], np.uint8)
    cv2.circle(mask, (img.shape[1] // 2, img.shape[0] // 2), int(0.48 * min(img.shape[:2])), 255, -1)
    return cv2.bitwise_and(out, out, mask=mask)


def prepare_aptos(src: Path, out: Path, size: int = 384, ben: bool = False, val_frac: float = 0.2,
                  seed: int = 0) -> None:
    rows = list(csv.DictReader(open(src / "train.csv")))
    rng = np.random.default_rng(seed)
    # stratify the split by GRADE, so every severity is represented in val
    by_grade: dict[int, list] = {}
    for r in rows:
        by_grade.setdefault(int(r["diagnosis"]), []).append(r)
    manifest = []
    for g, rs in by_grade.items():
        idx = rng.permutation(len(rs))
        k = int(round(val_frac * len(rs)))
        for j, i in enumerate(idx):
            r = rs[i]
            split = "val" if j < k else "train"
            label = "normal" if g == 0 else "abnormal"
            img = cv2.imread(str(src / "train_images" / f"{r['id_code']}.png"))
            if img is None:
                continue
            img = cv2.resize(crop_fundus(img), (size, size), interpolation=cv2.INTER_AREA)
            if ben:
                img = ben_graham(img)
            p = out / split / label / f"{r['id_code']}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(p), img)
            manifest.append({"file": p.name, "split": split, "label": label, "grade": g})
    with open(out / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file", "split", "label", "grade"])
        w.writeheader(); w.writerows(manifest)
    print(f"{len(manifest)} images -> {out} (manifest.csv keeps the 0-4 grade)")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", choices=["aptos"])
    ap.add_argument("src")
    ap.add_argument("-o", "--out", default="data/aptos")
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--ben-graham", action="store_true")
    a = ap.parse_args(argv)
    prepare_aptos(Path(a.src), Path(a.out), a.size, a.ben_graham)


if __name__ == "__main__":
    main()
