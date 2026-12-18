"""Reproduce every result in the README (about 30 min on a 4-core CPU).

    python demo.py              # download data, kNN baseline, CNN, full evaluation
    python demo.py --skip-train # only re-run the evaluation with the trained models in runs/

Steps: get_data.py -> classical.py (kNN) -> train_cnn.py (ResNet-18, frozen
backbone + head, then 2 epochs fine-tuning the last block) -> evaluate.py.
"""
import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # this folder, for cvcommon/

HERE = Path(__file__).resolve().parent


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip-train", action="store_true")
    a = ap.parse_args(argv)
    import classical, evaluate, get_data, train_cnn
    data, runs, out = HERE / "data", HERE / "runs", HERE / "outputs"
    if not (data / "split.csv").exists():
        get_data.main([])
    if not a.skip_train:
        classical.main([str(data / "split.csv"), "-o", str(runs / "knn")])
        train_cnn.main([str(data / "split.csv"), "-o", str(runs / "cnn"), "--arch", "resnet18",
                        "--fine-tune-epochs", "2"])
    evaluate.main(["--knn", str(runs / "knn"), "--cnn", str(runs / "cnn"), "-o", str(out)])
    shutil.copy(runs / "knn" / "report.json", out / "report_knn.json")
    shutil.copy(runs / "cnn" / "report.json", out / "report_cnn.json")
    for p in (runs / "cnn").glob("curves_*.png"):
        shutil.copy(p, out / p.name)
    import torch
    ck = torch.load(runs / "cnn" / "model.pt", weights_only=False)
    ck["state_dict"] = {k: v.half() if v.is_floating_point() else v for k, v in ck["state_dict"].items()}
    torch.save(ck, out / "model.pt")        # half precision: 22 MB, same predictions


if __name__ == "__main__":
    main()
