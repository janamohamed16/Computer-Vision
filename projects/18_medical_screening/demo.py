"""Smoke run on synthetic fundus images: train, then screening evaluation.

Writes to runs/demo/ so the real APTOS results in outputs/ are not touched.
"""
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # this folder, for cvcommon/

import evaluate
from cvcommon import dl
from synthetic import make_dataset

OUT = Path(__file__).parent / "runs" / "demo"


def main() -> None:
    data = OUT / "synthetic_fundus"
    if data.exists():
        shutil.rmtree(data)
    make_dataset(data, n=500)
    dl.run_training(data, OUT / "run", arch="smallcnn", epochs=15, img_size=128, batch_size=32,
                    pretrained=False, freeze=False, lr=2e-3, balance="loss")
    evaluate.main([str(OUT / "run" / "model.pt"), str(data / "val"), "--manifest", str(data / "manifest.csv"),
                   "--target-sensitivity", "0.95", "-o", str(OUT / "eval")])


if __name__ == "__main__":
    main()
