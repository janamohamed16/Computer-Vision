"""Screening-style evaluation (Week 11) + interpretability (Week 12).

    python evaluate.py runs/aptos/model.pt data/aptos/val --manifest data/aptos/manifest.csv \
        --target-sensitivity 0.95 -o runs/aptos/eval

Reports, at the default 0.5 threshold AND at the threshold that reaches the
target sensitivity on this set: confusion matrix, precision / recall,
sensitivity / specificity, ROC-AUC; recall stratified by severity grade
(stretch goal: does the model miss mild cases more than severe ones?);
occlusion maps for the most confident true positives and the false negatives.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # this folder, for cvcommon/

import cv2
import numpy as np
from torch.utils.data import DataLoader

from cvcommon import dl
from cvcommon.io import imread, imwrite


def threshold_for_sensitivity(y: np.ndarray, p_pos: np.ndarray, target: float) -> float:
    """Highest threshold whose sensitivity on (y, p_pos) is >= target."""
    pos = np.sort(p_pos[y == 1])[::-1]
    if len(pos) == 0:
        return 0.5
    k = int(np.ceil(target * len(pos))) - 1
    return float(pos[min(max(k, 0), len(pos) - 1)])


def plot_roc(y, p, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_auc_score, roc_curve
    if len(np.unique(y)) < 2:
        return
    fpr, tpr, _ = roc_curve(y, p)
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.plot(fpr, tpr, label=f"AUC {roc_auc_score(y, p):.3f}")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("1 - specificity"); ax.set_ylabel("sensitivity"); ax.legend(loc="lower right")
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def evaluate(model_path: str, data_dir: str, out_dir: str, manifest: str | None = None,
             target_sensitivity: float = 0.95, n_maps: int = 4) -> dict:
    from torchvision.datasets import ImageFolder
    model, meta = dl.load_checkpoint(model_path)
    classes = meta["class_names"]
    pos_name = "abnormal" if "abnormal" in classes else [c for c in classes if c.lower() != "normal"][0]
    pos = classes.index(pos_name)
    base = ImageFolder(data_dir)
    if base.classes != classes:
        raise ValueError(f"folder classes {base.classes} != model classes {classes}")
    ds = dl._Transformed(base, range(len(base)), dl.transforms(meta["img_size"], False))
    y, prob = dl.predict_proba(model, DataLoader(ds, 32))
    yb = (y == pos).astype(int)
    p_pos = prob[:, pos]
    # reorder to [negative, positive] for the binary report
    prob2 = np.stack([1 - p_pos, p_pos], 1)
    names = ["normal", pos_name]
    out = Path(out_dir)
    rep = {"default_threshold": dl.classification_report(yb, prob2, names, threshold=0.5)}
    t = threshold_for_sensitivity(yb, p_pos, target_sensitivity)
    rep[f"threshold_for_sensitivity_{target_sensitivity:g}"] = {
        "threshold": t, **dl.classification_report(yb, prob2, names, threshold=t)}
    dl.plot_confusion(rep["default_threshold"]["confusion_matrix"], names, out / "confusion_default.png",
                      "threshold 0.5")
    plot_roc(yb, p_pos, out / "roc.png")
    if manifest:
        grade = {r["file"]: int(r["grade"]) for r in csv.DictReader(open(manifest))}
        files = [Path(p).name for p, _ in base.samples]
        g = np.array([grade.get(f, -1) for f in files])
        strat = {}
        for gv in sorted(set(g.tolist()) - {-1}):
            m = g == gv
            pred = p_pos[m] >= 0.5
            key = "specificity (correctly normal)" if gv == 0 else "recall (flagged abnormal)"
            strat[f"grade_{gv}"] = {"n": int(m.sum()), key: float(pred.mean() if gv else 1 - pred.mean())}
        rep["by_grade"] = strat
    # interpretability on a few cases
    paths = [p for p, _ in base.samples]
    tp = [i for i in np.argsort(-p_pos) if yb[i] == 1 and p_pos[i] >= 0.5][:n_maps]
    fn = [i for i in np.argsort(p_pos) if yb[i] == 1 and p_pos[i] < 0.5][:n_maps]
    for tag, idx in (("true_positive", tp), ("false_negative", fn)):
        for i in idx:
            img = imread(paths[i])
            x = dl.bgr_to_tensor(img, meta["img_size"])
            heat = dl.occlusion_map(model, x, pos, patch=meta["img_size"] // 8, stride=meta["img_size"] // 16)
            vis = dl.overlay_heatmap(cv2.resize(img, (x.shape[3], x.shape[2])), heat)
            imwrite(out / "occlusion" / f"{tag}_{Path(paths[i]).stem}_p{p_pos[i]:.2f}.jpg", vis)
    dl.save_json(rep, out / "evaluation.json")
    return rep


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("data", help="ImageFolder with the evaluation images")
    ap.add_argument("--manifest", help="manifest.csv with grades (from data.py)")
    ap.add_argument("--target-sensitivity", type=float, default=0.95)
    ap.add_argument("-o", "--out", default="runs/eval")
    a = ap.parse_args(argv)
    rep = evaluate(a.model, a.data, a.out, a.manifest, a.target_sensitivity)
    d = rep["default_threshold"]
    print(f"threshold 0.5: sensitivity {d['sensitivity']:.3f}  specificity {d['specificity']:.3f}  "
          f"AUC {d.get('roc_auc', float('nan')):.3f}")
    k = [k for k in rep if k.startswith("threshold_for")][0]
    print(f"{k}: t={rep[k]['threshold']:.3f}  sensitivity {rep[k]['sensitivity']:.3f}  "
          f"specificity {rep[k]['specificity']:.3f}")
    for g, v in rep.get("by_grade", {}).items():
        print(f"  {g}: {v}")


if __name__ == "__main__":
    main()
