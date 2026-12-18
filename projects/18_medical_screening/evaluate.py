"""Screening-style evaluation (Week 11) + interpretability (Week 12).

    python evaluate.py runs/aptos/model.pt data/split.csv -o outputs/eval      # APTOS (get_data.py)
    python evaluate.py model.pt some_image_folder --manifest manifest.csv -o eval   # any ImageFolder

With a split CSV the decision thresholds are CHOSEN ON THE VALIDATION SPLIT
and then applied unchanged to the held-out TEST split (choosing a threshold
on the test set itself would be optimistic).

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


# ---------------------------------------------------------------- split CSV
def _probs(model, meta, rows, pos):
    from cvcommon.transfer import CsvImages
    names = meta["class_names"]
    ds = CsvImages(rows, names, dl.transforms(meta["img_size"], False))
    y, prob = dl.predict_proba(model, DataLoader(ds, 32, num_workers=3))
    return (y == pos).astype(int), prob[:, pos]


def plot_pr(y, p, path: Path, points: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
    fig, ax = plt.subplots(1, 2, figsize=(9, 4))
    fpr, tpr, _ = roc_curve(y, p)
    ax[0].plot(fpr, tpr, label=f"ROC-AUC {roc_auc_score(y, p):.3f}")
    ax[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    pr, rc, _ = precision_recall_curve(y, p)
    ax[1].plot(rc, pr, label=f"average precision {average_precision_score(y, p):.3f}")
    for name, r in points.items():
        ax[0].plot(1 - r["specificity"], r["sensitivity"], "o", label=name)
        prec = r["per_class"][r["class_names"][1]]["precision"]
        ax[1].plot(r["sensitivity"], prec, "o", label=name)
    ax[0].set_xlabel("1 - specificity"); ax[0].set_ylabel("sensitivity"); ax[0].set_title("ROC (test)")
    ax[1].set_xlabel("recall (sensitivity)"); ax[1].set_ylabel("precision"); ax[1].set_title("Precision-recall (test)")
    ax[0].legend(loc="lower right", fontsize=8); ax[1].legend(loc="lower left", fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def evaluate_split(model_path: str, split_csv: str, out_dir: str, target_sensitivity: float = 0.95,
                   n_maps: int = 5) -> dict:
    from sklearn.metrics import roc_auc_score
    from cvcommon.transfer import read_split
    model, meta = dl.load_checkpoint(model_path)
    classes = meta["class_names"]
    pos = classes.index("abnormal")
    rows = read_split(split_csv)
    val = [r for r in rows if r["split"] == "val"]
    test = [r for r in rows if r["split"] == "test"]
    yv, pv = _probs(model, meta, val, pos)
    yt, pt = _probs(model, meta, test, pos)
    names = ["normal", "abnormal"]
    prob2 = np.stack([1 - pt, pt], 1)
    # thresholds from VAL
    t_sens = threshold_for_sensitivity(yv, pv, target_sensitivity)
    from sklearn.metrics import roc_curve
    fpr, tpr, thr = roc_curve(yv, pv)
    t_youden = float(thr[np.argmax(tpr - fpr)])
    out = Path(out_dir)
    rep = {"n_test": len(test), "test_roc_auc": float(roc_auc_score(yt, pt)),
           "val_roc_auc": float(roc_auc_score(yv, pv)), "thresholds": {}}
    for name, t in (("default 0.5", 0.5), ("Youden (val)", t_youden),
                    (f"sensitivity {target_sensitivity:.0%} (val)", t_sens)):
        r = dl.classification_report(yt, prob2, names, threshold=t)
        r["threshold"] = t
        g = np.array([int(x["grade"]) for x in test])
        pred = pt >= t
        r["by_grade"] = {int(gv): {"n": int((g == gv).sum()),
                                   ("specificity" if gv == 0 else "recall"):
                                       float((~pred[g == gv]).mean() if gv == 0 else pred[g == gv].mean())}
                         for gv in sorted(set(g.tolist()))}
        rep["thresholds"][name] = r
    plot_pr(yt, pt, out / "roc_pr.png", rep["thresholds"])
    for name, r in rep["thresholds"].items():
        fn = "confusion_" + name.split(" (")[0].replace(" ", "_").replace("%", "").replace(".", "") + ".png"
        dl.plot_confusion(r["confusion_matrix"], names, out / fn, f"test set, threshold {r['threshold']:.2f} ({name})")
        r["confusion_png"] = fn
    # recall-by-grade figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3.4))
    grades = ["1 mild", "2 moderate", "3 severe", "4 prolif."]
    w = 0.8 / len(rep["thresholds"])
    for k, (name, r) in enumerate(rep["thresholds"].items()):
        vals = [r["by_grade"][g]["recall"] for g in (1, 2, 3, 4)]
        ax.bar(np.arange(4) + k * w, vals, w, label=f"{name}: t={r['threshold']:.2f}")
    ax.set_xticks(np.arange(4) + w, grades); ax.set_ylim(0, 1.05); ax.set_ylabel("recall (flagged abnormal)")
    ax.set_title("Test recall by severity grade"); ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(out / "recall_by_grade.png", dpi=120); plt.close(fig)
    # occlusion maps: confident true positives, and missed cases at the screening threshold
    tp = [i for i in np.argsort(-pt) if yt[i] == 1][:n_maps]
    fn = [i for i in np.argsort(pt) if yt[i] == 1 and pt[i] < t_sens][:n_maps]
    tiles = []
    for tag, idx in (("caught", tp), ("missed", fn)):
        for i in idx:
            img = imread(test[i]["path"])
            x = dl.bgr_to_tensor(img, meta["img_size"])
            heat = dl.occlusion_map(model, x, pos, patch=meta["img_size"] // 7, stride=meta["img_size"] // 14)
            vis = dl.overlay_heatmap(cv2.resize(img, (x.shape[3], x.shape[2])), heat)
            both = np.hstack([cv2.resize(img, (x.shape[3], x.shape[2])), vis])
            cv2.putText(both, f"{tag}: grade {test[i]['grade']}, p={pt[i]:.2f}", (6, 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            imwrite(out / "occlusion" / f"{tag}_grade{test[i]['grade']}_p{pt[i]:.2f}.jpg", both)
            tiles.append(both)
    if tiles:
        rows_ = [np.hstack(tiles[k:k + 2]) for k in range(0, len(tiles) - 1, 2)]
        imwrite(out / "occlusion_grid.jpg", np.vstack(rows_))
    dl.save_json(rep, out / "evaluation.json")
    return rep


def results_md(rep: dict) -> str:
    md = [f"Test set: {rep['n_test']} photos. ROC-AUC {rep['test_roc_auc']:.3f} (val {rep['val_roc_auc']:.3f}).", "",
          "| threshold (chosen on val) | t | sensitivity | specificity | precision (abnormal) | accuracy | balanced acc. |",
          "|---|---|---|---|---|---|---|"]
    for name, r in rep["thresholds"].items():
        md.append(f"| {name} | {r['threshold']:.2f} | {r['sensitivity']:.3f} | {r['specificity']:.3f} | "
                  f"{r['per_class']['abnormal']['precision']:.3f} | {r['accuracy']:.3f} | {r['balanced_accuracy']:.3f} |")
    md += ["", "Recall by severity grade (test):", "",
           "| threshold | " + " | ".join(f"grade {g} (n={n})" for g, n in
                                         [(g, v["n"]) for g, v in next(iter(rep["thresholds"].values()))["by_grade"].items() if g > 0]) + " | grade 0 specificity |",
           "|---|---|---|---|---|---|"]
    for name, r in rep["thresholds"].items():
        bg = r["by_grade"]
        md.append(f"| {name} | " + " | ".join(f"{bg[g]['recall']:.2f}" for g in (1, 2, 3, 4)) +
                  f" | {bg[0]['specificity']:.2f} |")
    return "\n".join(md) + "\n"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("data", help="split CSV (from get_data.py) or an ImageFolder")
    ap.add_argument("--manifest", help="manifest.csv with grades (from data.py)")
    ap.add_argument("--target-sensitivity", type=float, default=0.95)
    ap.add_argument("-o", "--out", default="runs/eval")
    a = ap.parse_args(argv)
    if a.data.endswith(".csv"):
        rep = evaluate_split(a.model, a.data, a.out, a.target_sensitivity)
        md = results_md(rep)
        (Path(a.out) / "results.md").write_text(md)
        print(md)
        return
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
