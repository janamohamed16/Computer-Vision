"""Train the Arabic character classifier on an ImageFolder tree (see data.py).

    python train.py data/ahcd -o runs/ahcd --arch resnet18 --img-size 64 --epochs 10
    python train.py data/ahcd -o runs/ahcd_small --arch smallcnn --no-pretrained --img-size 32

Horizontal flips are disabled (a mirrored letter is a different letter).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # this folder, for cvcommon/

from cvcommon import dl


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    dl.add_training_args(ap, arch="resnet18", img_size=64, epochs=10)
    a = ap.parse_args(argv)
    return dl.run_training(a.data, a.out, grayscale=True, hflip=False, **dl.training_kwargs(a))


if __name__ == "__main__":
    main()
