"""Download the Sapota fruit dataset and make a fruit-grouped split.

    python get_data.py            # -> data/images/*.jpg, data/split.csv (path,label,split,group)
    python get_data.py --avocado  # only the Hass avocado ripening set for avocado.py -> data/avocado (~1 GB)

Source: Bhatt & Joshi 2025, "Dedicated dataset of Sapota (Manilkara zapota)
fruit for machine vision applications", Data in Brief (CC BY 4.0), the copy on
Hugging Face ``Project-AgML/sapota_fruit_size_classification``: 6,010 photos
(224x224) in 4 grades, Large 1,451 / Medium 1,416 / Small 1,443 / Spoiled 1,700.

Why a grouped split: each fruit was photographed several times (turned
between shots), and the dataset does not say which photos show the same fruit.
A random split would put photos of one fruit in train AND test. Here photos
are grouped by appearance: the fruit is cropped (sapota.segment), described by
an ImageNet ResNet-18 embedding, and photos of the same grade whose embeddings
are very close (cosine distance < 0.04, average linkage) form one group. Groups,
not photos, are split 70 / 15 / 15 per grade.
"""
from __future__ import annotations

import csv
import io
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import cv2
import numpy as np

from sapota import CLASSES, segment

DATA = HERE / "data"
REPO = "Project-AgML/sapota_fruit_size_classification"


def crop(rgb):
    m = segment(rgb[..., ::-1].copy())
    if m is None:
        return cv2.resize(rgb, (96, 96))
    ys, xs = np.nonzero(m)
    p = 4
    return cv2.resize(rgb[max(0, ys.min() - p):ys.max() + p, max(0, xs.min() - p):xs.max() + p], (96, 96))


def embed(crops):
    import torch
    import torchvision
    m = torchvision.models.resnet18(weights="DEFAULT")
    m.fc = torch.nn.Identity()
    m.eval()
    X = torch.tensor(np.stack(crops)).permute(0, 3, 1, 2).float() / 255
    X = (X - torch.tensor([.485, .456, .406])[:, None, None]) / torch.tensor([.229, .224, .225])[:, None, None]
    with torch.no_grad():
        E = torch.cat([m(X[i:i + 256]) for i in range(0, len(X), 256)])
    return torch.nn.functional.normalize(E, dim=1).numpy()


def main():
    import pandas as pd
    from huggingface_hub import hf_hub_download
    from PIL import Image
    from sklearn.cluster import AgglomerativeClustering

    df = pd.read_parquet(hf_hub_download(REPO, "data/train-00000-of-00001.parquet", repo_type="dataset"))
    (DATA / "images").mkdir(parents=True, exist_ok=True)
    rgbs = []
    for i, b in enumerate(df["image"]):
        rgb = np.asarray(Image.open(io.BytesIO(b["bytes"])).convert("RGB"))
        p = DATA / "images" / f"{i:05d}.jpg"
        if not p.exists():
            p.write_bytes(b["bytes"])
        rgbs.append(rgb)
    print(f"{len(rgbs)} photos written")
    E = embed([crop(r) for r in rgbs])
    y = df["label"].to_numpy()
    rng = np.random.default_rng(0)
    rows = []
    for c in range(len(CLASSES)):
        idx = np.where(y == c)[0]
        lab = AgglomerativeClustering(n_clusters=None, distance_threshold=0.04, metric="cosine",
                                      linkage="average").fit_predict(E[idx])
        groups = rng.permutation(np.unique(lab))
        n = len(groups)
        split = {gr: ("train" if k < 0.7 * n else "val" if k < 0.85 * n else "test") for k, gr in enumerate(groups)}
        sizes = np.bincount(lab)
        print(f"{CLASSES[c]}: {len(idx)} photos in {n} groups (median {np.median(sizes):.0f}, max {sizes.max()})")
        for i, gr in zip(idx, lab):
            rows.append({"path": f"images/{i:05d}.jpg", "label": CLASSES[c], "split": split[gr], "group": f"{c}_{gr}"})
    rows.sort(key=lambda r: r["path"])
    with open(DATA / "split.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["path", "label", "split", "group"])
        w.writeheader()
        w.writerows(rows)
    for s in ("train", "val", "test"):
        print(s, sum(r["split"] == s for r in rows))


def get_avocado():
    """'Hass' Avocado Ripening Photographic Dataset (Xavier et al. 2024, CC BY 4.0), HF copy."""
    from huggingface_hub import snapshot_download
    out = HERE / "data" / "avocado"
    snapshot_download("c2p-cmd/hass_avocado", repo_type="dataset", local_dir=out, max_workers=8)
    print("->", out)


if __name__ == "__main__":
    if "--avocado" in sys.argv:
        get_avocado()
    else:
        main()
