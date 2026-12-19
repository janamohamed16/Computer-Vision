"""Train the Arabic character classifier on an ImageFolder tree (see data.py).

    python train.py data/split.csv -o runs/hijja --arch resnet18 --img-size 64 --fine-tune-epochs 6
    python train.py data/ahcd -o runs/ahcd --arch resnet18 --img-size 64 --epochs 10      # ImageFolder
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
    ap.add_argument("--unfreeze-blocks", type=int, default=3)
    a = ap.parse_args(argv)
    if a.data.endswith(".csv"):
        from cvcommon import transfer
        rows = transfer.read_split(a.data)
        classes = sorted({r["label"] for r in rows})
        return transfer.run(rows, classes, a.out, arch=a.arch, img_size=a.img_size, head_epochs=max(a.epochs, 30),
                            fine_tune_epochs=a.fine_tune_epochs, unfreeze_blocks=a.unfreeze_blocks,
                            grayscale=True, hflip=False, batch_size=64)[1]
    return dl.run_training(a.data, a.out, grayscale=True, hflip=False, **dl.training_kwargs(a))


if __name__ == "__main__":
    main()
