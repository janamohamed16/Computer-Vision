"""End-to-end smoke run on synthetic leaves (CPU, about a minute).

For real results download a PlantVillage subset and run compare.py with
``--arch resnet18`` (pretrained) instead of the small from-scratch CNN.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, for cvcommon
import shutil

import compare
from synthetic import make_dataset

OUT = Path(__file__).parent / "outputs"


def main() -> None:
    data = OUT / "synthetic_leaves"
    if data.exists():
        shutil.rmtree(data)
    make_dataset(data, per_class=40)
    print(compare.compare(str(data), str(OUT / "compare"), arch="smallcnn", epochs=12, img_size=128,
                          batch_size=32, pretrained=False, freeze=False, fine_tune_epochs=0,
                          lr=2e-3, balance="none", seed=0))


if __name__ == "__main__":
    main()
