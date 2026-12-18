"""Run both models on the same split and report the accuracy delta.

    python compare.py data/plantvillage_subset -o runs/compare [--arch resnet18 --epochs 8]
Writes runs/compare/comparison.md.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # this folder, for cvcommon/

import classical
from cvcommon import dl


def compare(data: str, out: str, **train_kw) -> str:
    out_p = Path(out)
    knn = classical.run(data, out_p / "knn")
    cnn = dl.run_training(data, out_p / "cnn", **train_kw)
    rows = [("kNN (colour + LBP + GLCM)", knn), (f"CNN ({cnn['arch']}, {'frozen pretrained backbone' if cnn['frozen_backbone'] else 'trained from scratch'})", cnn)]
    md = ["| model | accuracy | balanced acc. | macro-F1 |", "|---|---|---|---|"]
    for name, r in rows:
        md.append(f"| {name} | {r['accuracy']:.3f} | {r['balanced_accuracy']:.3f} | {r['macro_f1']:.3f} |")
    delta = cnn["accuracy"] - knn["accuracy"]
    md.append("")
    md.append(f"**Accuracy delta (CNN - kNN): {delta:+.3f}** on {cnn['n']} validation images.")
    md.append("")
    md.append("Per-class recall:")
    md.append("")
    md.append("| class | kNN | CNN |")
    md.append("|---|---|---|")
    for c in cnn["class_names"]:
        md.append(f"| {c} | {knn['per_class'][c]['recall']:.2f} | {cnn['per_class'][c]['recall']:.2f} |")
    text = "\n".join(md) + "\n"
    (out_p / "comparison.md").write_text(text)
    return text


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    dl.add_training_args(ap, arch="resnet18", img_size=224, epochs=8)
    a = ap.parse_args(argv)
    print(compare(a.data, a.out, **dl.training_kwargs(a)))


if __name__ == "__main__":
    main()
