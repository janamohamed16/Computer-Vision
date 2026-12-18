"""Fine-tune a CNN to grade sapota photos (Large / Medium / Small / Spoiled).

    python train.py data/split.csv -o outputs/cnn

Frozen ImageNet ResNet-18 + new head (cached features), then the last 2
blocks are fine-tuned with augmentation. Note: horizontal flips are fine,
but no random resizing is used, because size IS the label here.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cvcommon import dl, transfer
from sapota import CLASSES


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    dl.add_training_args(ap, arch="resnet18", img_size=224, epochs=40)
    ap.set_defaults(fine_tune_epochs=4)
    ap.add_argument("--unfreeze-blocks", type=int, default=2)
    a = ap.parse_args(argv)
    dl.KEEP_SCALE = True      # size is the label: no zoom augmentation
    rows = transfer.read_split(a.data)
    return transfer.run(rows, CLASSES, a.out, arch=a.arch, img_size=a.img_size, head_epochs=a.epochs,
                        fine_tune_epochs=a.fine_tune_epochs, unfreeze_blocks=a.unfreeze_blocks)[1]


if __name__ == "__main__":
    main()
