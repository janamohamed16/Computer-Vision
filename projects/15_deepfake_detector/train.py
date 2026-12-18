"""Train the real-vs-fake frame classifier on face crops (see extract_faces.py).

    python train.py data/ffpp -o runs/ffpp --arch efficientnet_b0 --epochs 6 \
        --fine-tune-epochs 4 --balance loss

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
    a = ap.parse_args(argv)
    return dl.run_training(a.data, a.out, **dl.training_kwargs(a))


if __name__ == "__main__":
    main()
