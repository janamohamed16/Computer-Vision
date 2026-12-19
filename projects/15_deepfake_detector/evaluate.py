"""Evaluate the deepfake detector on held-out FaceForensics++ identities.

    python evaluate.py runs/ffpp data/split.csv -o outputs/eval

Uses the trained model (runs/ffpp/model.pt) and its test-set probabilities
(test_probs.npy, same row order as the test rows of split.csv).

  * frame level: ROC-AUC, accuracy and balanced accuracy, at 0.5 and at the
    threshold that maximises balanced accuracy on the validation identities
  * video level: the mean fake-probability over a video's 10 frames (how a
    detector is used in practice: one verdict per clip)
  * per manipulation method: share of fake videos caught (Deepfakes,
    Face2Face, FaceSwap, NeuralTextures) and share of real videos passed
  * generalisation to unseen methods: a head on frozen ImageNet features
    trained on originals + Deepfakes + Face2Face only, tested on FaceSwap +
    NeuralTextures, compared with the same head trained on all four methods
    (the known weakness of deepfake detectors: new generators)
  * Grad-CAM maps: where in the face the model finds evidence
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # this folder, for cvcommon/

import cv2
import numpy as np
import torch

from cvcommon import dl, transfer

HERE = Path(__file__).resolve().parent
METHODS = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]


def auc(y, p):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, p)) if len(set(y)) == 2 else float("nan")


def bal_acc(y, p, t):
    y, pred = np.asarray(y), np.asarray(p) >= t
    return float(np.mean([(pred[y == c] == bool(c)).mean() for c in (0, 1) if (y == c).any()]))


def best_threshold(y, p):
    ts = np.unique(np.quantile(p, np.linspace(0.01, 0.99, 99)))
    return float(max(ts, key=lambda t: bal_acc(y, p, t)))


def probs_for(model, meta, rows):
    L = torch.utils.data.DataLoader(transfer.CsvImages(rows, meta["class_names"], dl.transforms(meta["img_size"], False)),
                                    batch_size=64, num_workers=3)
    _, p = dl.predict_proba(model, L)
    return p[:, 1]


def video_level(rows, p):
    v = defaultdict(list)
    for r, q in zip(rows, p):
        v[(r["method"], r["video"])].append(q)
    keys = sorted(v)
    return keys, np.array([np.mean(v[k]) for k in keys]), np.array([0 if k[0] == "original" else 1 for k in keys])


def features(rows, arch="efficientnet_b0", img_size=224):
    model = dl.build_model(arch, 2, pretrained=True)
    L = torch.utils.data.DataLoader(transfer.CsvImages(rows, ["real", "fake"], dl.transforms(img_size, False)),
                                    batch_size=64, num_workers=3)
    X, _ = transfer.extract_features(model, L, log=lambda s: None)
    return X.numpy()


def unseen_methods(rows, log) -> dict:
    """Frozen-feature head: seen methods vs unseen methods (3 frames per video)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    sub = [r for r in rows if int(Path(r["path"]).stem.split("_")[-1]) % 3 == 0]
    tr = [r for r in sub if r["split"] == "train"]
    te = [r for r in sub if r["split"] == "test"]
    log(f"  unseen-method experiment: {len(tr)} train / {len(te)} test frames, extracting features")
    Xtr, Xte = features(tr), features(te)
    ytr = np.array([r["label"] == "fake" for r in tr], int)
    mtr = np.array([r["method"] for r in tr])
    mte = np.array([r["method"] for r in te])
    yte = np.array([r["label"] == "fake" for r in te], int)
    sc = StandardScaler().fit(Xtr)
    out = {}
    for name, keep in (("all four methods", np.ones(len(tr), bool)),
                       ("Deepfakes + Face2Face only", np.isin(mtr, ["original", "Deepfakes", "Face2Face"]))):
        clf = LogisticRegression(max_iter=2000, C=0.5, class_weight="balanced").fit(sc.transform(Xtr[keep]), ytr[keep])
        p = clf.predict_proba(sc.transform(Xte))[:, 1]
        res = {}
        for m in METHODS:
            sel = (mte == m) | (mte == "original")
            res[m] = auc(yte[sel], p[sel])
        out[name] = res
        log(f"    trained on {name}: " + ", ".join(f"{m} AUC {v:.3f}" for m, v in res.items()))
    return out


def gradcams(model, meta, rows, p, out: Path, thr: float):
    picks = []
    for m in ["original"] + METHODS:
        idx = [i for i, r in enumerate(rows) if r["method"] == m]
        good = [i for i in idx if (p[i] >= thr) == (m != "original")]
        if good:
            picks.append(good[len(good) // 2])
    tiles = []
    for i in picks:
        img = cv2.imread(rows[i]["path"])
        x = dl.bgr_to_tensor(img, meta["img_size"])
        heat = dl.grad_cam(model, x, 1)
        vis = dl.overlay_heatmap(cv2.resize(img, (meta["img_size"],) * 2), heat)
        cv2.putText(vis, f"{rows[i]['method']} p={p[i]:.2f}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(np.hstack([cv2.resize(img, (meta["img_size"],) * 2), vis]))
    if tiles:
        cv2.imwrite(str(out / "gradcam.jpg"), np.vstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 88])


def plot_roc(curves: dict, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    for name, (y, p) in curves.items():
        f, t, _ = roc_curve(y, p)
        ax.plot(f, t, label=f"{name} (AUC {auc(y, p):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("false positive rate (real flagged)")
    ax.set_ylabel("true positive rate (fake caught)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="training output folder (model.pt, test_probs.npy)")
    ap.add_argument("split", help="data/split.csv")
    ap.add_argument("-o", "--out", default=str(HERE / "outputs" / "eval"))
    ap.add_argument("--skip-unseen", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = lambda s: print(s, flush=True)
    rows = transfer.read_split(a.split)
    test = [r for r in rows if r["split"] == "test"]
    val = [r for r in rows if r["split"] == "val"]
    p_test = np.load(Path(a.run) / "test_probs.npy")[:, 1]
    assert len(p_test) == len(test)
    model, meta = dl.load_checkpoint(Path(a.run) / "model.pt")
    log(f"validation probabilities for {len(val)} frames")
    p_val = probs_for(model, meta, val)
    y_val = np.array([r["label"] == "fake" for r in val], int)
    y_test = np.array([r["label"] == "fake" for r in test], int)
    t_frame = best_threshold(y_val, p_val)
    _, pv_val, yv_val = video_level(val, p_val)
    t_video = best_threshold(yv_val, pv_val)
    keys, pv, yv = video_level(test, p_test)
    res = {"frames": {"n": len(test), "auc": auc(y_test, p_test),
                      "acc@0.5": float(((p_test >= 0.5) == y_test).mean()), "bal_acc@0.5": bal_acc(y_test, p_test, 0.5),
                      "threshold_from_val": t_frame, "bal_acc@val_thr": bal_acc(y_test, p_test, t_frame)},
           "videos": {"n": len(keys), "auc": auc(yv, pv), "threshold_from_val": t_video,
                      "bal_acc@val_thr": bal_acc(yv, pv, t_video)}}
    methods = np.array([k[0] for k in keys])
    res["videos"]["caught_by_method"] = {m: float((pv[methods == m] >= t_video).mean()) for m in METHODS}
    res["videos"]["real_passed"] = float((pv[methods == "original"] < t_video).mean())
    res["videos"]["auc_by_method"] = {m: auc(yv[(methods == m) | (methods == "original")],
                                             pv[(methods == m) | (methods == "original")]) for m in METHODS}
    log(json.dumps(res, indent=1))
    plot_roc({"frame level": (y_test, p_test), "video level": (yv, pv)}, out / "roc.png")
    gradcams(model, meta, test, p_test, out, t_frame)
    if not a.skip_unseen:
        res["unseen_methods_frozen_head"] = unseen_methods(rows, log)
    json.dump(res, open(out / "results.json", "w"), indent=1)
    f, v = res["frames"], res["videos"]
    md = ["| level | n | ROC-AUC | balanced accuracy (threshold from validation) |", "|---|---|---|---|",
          f"| frame | {f['n']} | {f['auc']:.3f} | {f['bal_acc@val_thr']:.1%} |",
          f"| video (mean of 10 frames) | {v['n']} | {v['auc']:.3f} | {v['bal_acc@val_thr']:.1%} |", "",
          "| test videos | caught / passed | video AUC vs originals |", "|---|---|---|",
          f"| original (real) | {v['real_passed']:.0%} passed as real | - |"]
    md += [f"| {m} | {v['caught_by_method'][m]:.0%} caught | {v['auc_by_method'][m]:.3f} |" for m in METHODS]
    if "unseen_methods_frozen_head" in res:
        u = res["unseen_methods_frozen_head"]
        md += ["", "Frozen ImageNet features + logistic head, frame AUC per method (test identities):", "",
               "| trained on | " + " | ".join(METHODS) + " |", "|---|" + "---|" * len(METHODS)]
        md += [f"| {k} | " + " | ".join(f"{u[k][m]:.3f}" for m in METHODS) + " |" for k in u]
    (out / "results.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
