"""Transfer-learned CNN (Week 12): frozen ImageNet backbone + new head.

    python train_cnn.py data/plantvillage_subset -o runs/cnn --arch resnet18 --epochs 8
    python train_cnn.py data/... --fine-tune-epochs 3      # then unfreeze everything
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # this folder, for cvcommon/

from cvcommon import dl


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    dl.add_training_args(ap, arch="resnet18", img_size=224, epochs=8)
    a = ap.parse_args(argv)
    return dl.run_training(a.data, a.out, **dl.training_kwargs(a))


if __name__ == "__main__":
    main()
