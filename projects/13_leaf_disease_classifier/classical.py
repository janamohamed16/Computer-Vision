"""Classical baseline (Week 11): hand-crafted colour/texture features + kNN.

Features per leaf photo (after segmenting the leaf from the background):
    * HSV colour histograms of the leaf pixels (disease = colour change)
    * uniform LBP texture histogram (spots, powdery mildew, mosaic)
    * GLCM-style statistics (contrast, homogeneity, energy, entropy)
    * lesion share: fraction of leaf pixels that are not healthy green

    python classical.py data/split.csv -o runs/knn        # real data (get_data.py)
    python classical.py some_image_folder -o runs/knn     # any ImageFolder tree

With a split CSV, k and the weighting are chosen on the VAL split and the
report is on the held-out TEST split (same split as the CNN).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # this folder, for cvcommon/

import cv2
import numpy as np

from cvcommon.io import imread


def leaf_mask(img: np.ndarray) -> np.ndarray:
    """Leaf vs background: Otsu on saturation, keep the largest component."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    s = cv2.GaussianBlur(hsv[:, :, 1], (5, 5), 0)
    _, m = cv2.threshold(s, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        return np.full(m.shape, 255, np.uint8)
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    m = np.where(lab == k, 255, 0).astype(np.uint8)
    # fill holes (lesions can be unsaturated)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(m, cnts, -1, 255, -1)
    return m


def lbp_hist(gray: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Uniform 8-neighbour LBP (radius 1): 58 uniform codes + 1 'other' bin."""
    g = gray.astype(np.int16)
    c = g[1:-1, 1:-1]
    offs = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
    code = np.zeros(c.shape, np.uint8)
    for bit, (dy, dx) in enumerate(offs):
        nb = g[1 + dy:g.shape[0] - 1 + dy, 1 + dx:g.shape[1] - 1 + dx]
        code |= ((nb >= c).astype(np.uint8) << bit)
    # map to uniform patterns (<= 2 bit transitions)
    table = np.full(256, 58, np.int32)
    k = 0
    for v in range(256):
        b = [(v >> i) & 1 for i in range(8)]
        if sum(b[i] != b[(i + 1) % 8] for i in range(8)) <= 2:
            table[v] = k
            k += 1
    u = table[code][mask[1:-1, 1:-1] > 0]
    h = np.bincount(u, minlength=59).astype(np.float32)
    return h / max(h.sum(), 1)


def glcm_stats(gray: np.ndarray, mask: np.ndarray, levels: int = 16) -> np.ndarray:
    q = (gray.astype(np.int32) * levels // 256)
    feats = []
    for dy, dx in ((0, 1), (1, 0), (1, 1)):
        a = q[:q.shape[0] - dy, :q.shape[1] - dx]
        b = q[dy:, dx:]
        m = (mask[:mask.shape[0] - dy, :mask.shape[1] - dx] > 0) & (mask[dy:, dx:] > 0)
        P = np.bincount((a[m] * levels + b[m]).ravel(), minlength=levels * levels).reshape(levels, levels)
        P = P.astype(np.float64) + P.T
        P /= max(P.sum(), 1)
        i, j = np.indices(P.shape)
        nz = P[P > 0]
        feats += [(P * (i - j) ** 2).sum(), (P / (1 + np.abs(i - j))).sum(), (P ** 2).sum(),
                  -(nz * np.log2(nz)).sum()]
    return np.array(feats, np.float32)


def features(img: np.ndarray, size: int = 256) -> np.ndarray:
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    mask = leaf_mask(img)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    leaf = mask > 0
    h = np.histogram(hsv[:, :, 0][leaf], 18, (0, 180))[0]
    s = np.histogram(hsv[:, :, 1][leaf], 8, (0, 256))[0]
    v = np.histogram(hsv[:, :, 2][leaf], 8, (0, 256))[0]
    col = np.concatenate([h, s, v]).astype(np.float32)
    col /= max(leaf.sum(), 1)
    green = (hsv[:, :, 0] >= 35) & (hsv[:, :, 0] <= 85) & (hsv[:, :, 1] > 60)
    lesion = np.array([1 - (green & leaf).sum() / max(leaf.sum(), 1)], np.float32)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return np.concatenate([col, lbp_hist(gray, mask), glcm_stats(gray, mask), lesion])


def load_split(data_dir: str | Path, val_frac: float = 0.2, seed: int = 0):
    """Same stratified split as the CNN (cvcommon.dl.stratified_split)."""
    from torchvision.datasets import ImageFolder
    from cvcommon.dl import stratified_split
    base = ImageFolder(str(data_dir))
    tr, va = stratified_split(base.targets, val_frac, seed)
    paths = [p for p, _ in base.samples]
    return [paths[i] for i in tr], [base.targets[i] for i in tr], \
           [paths[i] for i in va], [base.targets[i] for i in va], base.classes


def _feat(path: str) -> np.ndarray:
    return features(imread(path))


def extract(paths, workers: int = 4) -> np.ndarray:
    from concurrent.futures import ProcessPoolExecutor
    if workers <= 1 or len(paths) < 200:
        return np.stack([_feat(p) for p in paths])
    with ProcessPoolExecutor(workers) as ex:
        return np.stack(list(ex.map(_feat, paths, chunksize=64)))


def run(data: str | Path, out_dir: str | Path, seed: int = 0, log=print) -> dict:
    """kNN baseline. ``data`` is a split CSV (train/val/test) or an ImageFolder."""
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from cvcommon.dl import balanced_accuracy, classification_report, plot_confusion, save_json
    if str(data).endswith(".csv"):
        from cvcommon.transfer import read_split
        rows = read_split(data)
        classes = sorted({r["label"] for r in rows})
        sp = {s: ([r["path"] for r in rows if r["split"] == s],
                  [classes.index(r["label"]) for r in rows if r["split"] == s]) for s in ("train", "val", "test")}
        trp, ytr = sp["train"]; vap, yva = sp["val"]; tep, yte = sp["test"]
    else:
        trp, ytr, vap, yva, classes = load_split(data, seed=seed)
        tep, yte = vap, yva
    import time
    t0 = time.time()
    Xtr, Xva, Xte = extract(trp), extract(vap), extract(tep)
    log(f"features: {Xtr.shape[1]}-d for {len(trp) + len(vap) + len(tep)} images ({time.time() - t0:.0f}s)")
    best, best_cfg = -1.0, None
    for k in (1, 3, 5, 7, 9, 15, 25):
        if k >= len(ytr):
            continue
        for w in ("uniform", "distance"):
            m = make_pipeline(StandardScaler(), KNeighborsClassifier(k, weights=w)).fit(Xtr, ytr)
            b = balanced_accuracy(np.asarray(yva), m.predict(Xva))
            if b > best:
                best, best_cfg = b, (k, w)
    k, w = best_cfg
    log(f"kNN: best on val k={k}, weights={w} (val balanced acc {best:.3f})")
    # final model: fit on train+val with the chosen k, evaluate on test
    model = make_pipeline(StandardScaler(), KNeighborsClassifier(k, weights=w))
    if tep is not vap:
        model.fit(np.vstack([Xtr, Xva]), list(ytr) + list(yva))
    else:
        model.fit(Xtr, ytr)
    prob = model.predict_proba(Xte)
    rep = classification_report(yte, prob, classes)
    rep["model"] = "kNN on colour+LBP+GLCM features"
    rep["best_params"] = {"n_neighbors": k, "weights": w, "val_balanced_accuracy": best}
    out = Path(out_dir)
    save_json(rep, out / "report.json")
    np.save(out / "test_probs.npy", prob)
    plot_confusion(rep["confusion_matrix"], classes, out / "confusion_matrix.png", "kNN baseline - test set")
    import joblib
    joblib.dump({"model": model, "classes": classes}, out / "knn.joblib")
    log(f"kNN TEST accuracy {rep['accuracy']:.4f} | balanced {rep['balanced_accuracy']:.4f} | macro-F1 {rep['macro_f1']:.4f}")
    return rep


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data")
    ap.add_argument("-o", "--out", default="runs/knn")
    a = ap.parse_args(argv)
    rep = run(a.data, a.out)
    print(json.dumps({k: rep[k] for k in ("accuracy", "balanced_accuracy", "macro_f1", "best_params")}, indent=2))


if __name__ == "__main__":
    main()
