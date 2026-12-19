"""Train the real-vs-fake frame classifier on face crops.

    python train.py data/split.csv -o runs/ffpp --arch efficientnet_b0 --fine-tune-epochs 4
    python train.py data/ffpp -o runs/ffpp --arch efficientnet_b0 --epochs 6 \
        --fine-tune-epochs 4 --balance loss          # ImageFolder (extract_faces.py)

FF++ has 4 manipulated videos per real one, so use ``--balance loss`` or
``--balance sampler`` and judge the model by balanced accuracy / ROC-AUC.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # this folder, for cvcommon/

from cvcommon import dl


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    dl.add_training_args(ap, arch="efficientnet_b0", img_size=224, epochs=6)
    ap.set_defaults(balance="loss")
    ap.add_argument("--unfreeze-blocks", type=int, default=3)
    a = ap.parse_args(argv)
    if a.data.endswith(".csv"):            # split.csv from get_data.py (identity-disjoint splits)
        from cvcommon import transfer
        rows = transfer.read_split(a.data)
        return transfer.run(rows, ["real", "fake"], a.out, arch=a.arch, img_size=a.img_size,
                            head_epochs=max(a.epochs, 40), fine_tune_epochs=a.fine_tune_epochs,
                            unfreeze_blocks=a.unfreeze_blocks, balance=a.balance)[1]
    return dl.run_training(a.data, a.out, **dl.training_kwargs(a))


if __name__ == "__main__":
    main()
