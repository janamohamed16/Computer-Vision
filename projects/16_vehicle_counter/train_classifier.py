"""Transfer-learned vehicle classifier on cropped detections (Week 12).

1. Collect crops:   python counter.py clip.mp4 --line ... --save-crops crops/
2. Fix the labels by moving files between crops/<class>/ folders
   (bus, car, motorcycle, truck); a few hundred crops are enough.
3. Train:           python train_classifier.py crops/ -o runs/vehicles --epochs 8
4. Count with it:   python counter.py clip.mp4 --line ... --model runs/vehicles/model.pt
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # this folder, for cvcommon/

from cvcommon import dl


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    dl.add_training_args(ap, arch="mobilenet_v3_small", img_size=128, epochs=8)
    a = ap.parse_args(argv)
    return dl.run_training(a.data, a.out, **dl.training_kwargs(a))


if __name__ == "__main__":
    main()
