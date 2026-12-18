"""Transfer-learned CNN (Week 12): frozen ImageNet backbone + new head,
then (optionally) fine-tune the last block.

    python train_cnn.py data/split.csv -o runs/cnn --arch resnet18 --fine-tune-epochs 2
    python train_cnn.py some_image_folder -o runs/cnn      # ImageFolder tree (quick tests)

The report (report.json, confusion_matrix.png) is on the held-out TEST split.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # this folder, for cvcommon/

from cvcommon import dl


def train_csv(split_csv, out, arch="resnet18", img_size=224, head_epochs=60, fine_tune_epochs=0,
              unfreeze_blocks=1, batch_size=32):
    from cvcommon import transfer
    rows = transfer.read_split(split_csv)
    classes = sorted({r["label"] for r in rows})
    return transfer.run(rows, classes, out, arch=arch, img_size=img_size, head_epochs=head_epochs,
                        fine_tune_epochs=fine_tune_epochs, unfreeze_blocks=unfreeze_blocks,
                        batch_size=batch_size)


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    dl.add_training_args(ap, arch="resnet18", img_size=224, epochs=60)
    ap.add_argument("--unfreeze-blocks", type=int, default=1)
    a = ap.parse_args(argv)
    if a.data.endswith(".csv"):
        return train_csv(a.data, a.out, a.arch, a.img_size, a.epochs, a.fine_tune_epochs,
                         a.unfreeze_blocks, a.batch_size)[1]
    return dl.run_training(a.data, a.out, **dl.training_kwargs(a))


if __name__ == "__main__":
    main()
