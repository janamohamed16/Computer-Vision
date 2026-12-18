"""Train the normal/abnormal screening classifier (frozen backbone + new head).

    python train.py data/aptos -o runs/aptos --arch resnet50 --epochs 8 --balance loss
    python train.py chest_xray/train -o runs/cxr --balance sampler

Class imbalance is the norm in medical data, so balancing defaults to a
class-weighted loss, and the best epoch is chosen by balanced accuracy.
Run evaluate.py afterwards for ROC, threshold choice and per-grade recall.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # this folder, for cvcommon/

from cvcommon import dl


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    dl.add_training_args(ap, arch="resnet50", img_size=320, epochs=8)
    ap.set_defaults(balance="loss")
    a = ap.parse_args(argv)
    return dl.run_training(a.data, a.out, **dl.training_kwargs(a))


if __name__ == "__main__":
    main()
