"""Train the normal/abnormal screening classifier (frozen backbone + new head).

    python train.py data/split.csv -o runs/aptos --arch efficientnet_b0 --fine-tune-epochs 4
    python train.py data/aptos -o runs/aptos --arch resnet50 --epochs 8 --balance loss   # ImageFolder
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
    ap.add_argument("--unfreeze-blocks", type=int, default=2)
    a = ap.parse_args(argv)
    if a.data.endswith(".csv"):
        from cvcommon import transfer
        rows = transfer.read_split(a.data)
        return transfer.run(rows, ["normal", "abnormal"], a.out, arch=a.arch, img_size=a.img_size,
                            head_epochs=max(a.epochs, 40), fine_tune_epochs=a.fine_tune_epochs,
                            unfreeze_blocks=a.unfreeze_blocks, balance=a.balance)[1]
    return dl.run_training(a.data, a.out, **dl.training_kwargs(a))


if __name__ == "__main__":
    main()
