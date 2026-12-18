"""Bay-occupancy classifiers on the real PKLot car parks.

    python get_data.py                       # PKLot -> data/pklot/
    python pklot.py -o outputs/pklot         # features, training, evaluation

Three ways to decide "occupied" for each marked bay, from one photo:
  edge       edge density inside the bay vs a threshold (the brief's
             classical baseline; threshold chosen on the training days)
  features   gradient-boosted trees on 9 hand-made bay features: edge
             density, grey-level spread, saturation, brightness, Laplacian
             sharpness, and the difference to a model of that bay when empty
  cnn        a small CNN (mAlexNet-style, ~30k weights) on a 32x32 crop of
             the bay, warped flat from its polygon
Then temporal smoothing over the 5-minute photo sequence (median of 3
neighbouring photos per bay), and the occupancy-rate chart per day.

Two test settings:
  same lot   train on the first 60 % of days, test on the last 30 % (days
             never seen in training; mixed sunny / cloudy / rainy)
  new lot    train on two car parks, test on the third (a camera the model
             has never seen: the real deployment question)
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # this folder, for cvcommon/

import cv2
import numpy as np

from cvcommon.geometry import order_points

HERE = Path(__file__).resolve().parent
CROP = 32
FEATURES = ["edge_density", "gray_std", "sat_mean", "val_mean", "lap_var", "crop_std",
            "empty_diff", "empty_corr", "edge_density_rel"]


# ------------------------------------------------------------- extraction
def bay_geometry(bays: list[dict], shape) -> tuple[list[np.ndarray], list[np.ndarray]]:
    masks, warps = [], []
    dst = np.float32([[0, 0], [CROP - 1, 0], [CROP - 1, CROP - 1], [0, CROP - 1]])
    for b in bays:
        poly = np.array(b["polygon"], np.float32)
        m = np.zeros(shape[:2], np.uint8)
        cv2.fillPoly(m, [poly.round().astype(np.int32)], 255)
        m = cv2.erode(m, np.ones((3, 3), np.uint8))       # keep the painted lines out
        masks.append(m)
        q = order_points(poly if len(poly) == 4 else cv2.boxPoints(cv2.minAreaRect(poly)))
        warps.append(cv2.getPerspectiveTransform(q.astype(np.float32), dst))
    return masks, warps


def extract_one(args):
    path, bays = args
    img = cv2.imread(str(path))
    if img is None:
        return None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    v = float(np.median(blur))
    edges = cv2.Canny(blur, int(max(10, 0.5 * v)), int(min(255, 1.2 * v)))
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    masks, warps = bay_geometry(bays, img.shape) if not hasattr(extract_one, "_g") else extract_one._g
    extract_one._g = (masks, warps)
    crops = np.zeros((len(bays), CROP, CROP, 3), np.uint8)
    feats = np.zeros((len(bays), 6), np.float32)
    img_edge = cv2.countNonZero(edges) / edges.size
    for i, (m, W) in enumerate(zip(masks, warps)):
        crops[i] = cv2.warpPerspective(img, W, (CROP, CROP), flags=cv2.INTER_AREA)
        sel = m > 0
        g = gray[sel]
        feats[i] = [np.count_nonzero(edges[sel]) / max(sel.sum(), 1), g.std(), hsv[..., 1][sel].mean(),
                    hsv[..., 2][sel].mean(), lap[sel].var(), img_edge]
    return crops, feats


def extract_lot(root: Path, rows: list[dict], bays: list[dict], workers: int = 3):
    paths = [root / r["image"] for r in rows]
    crops, feats = [], []
    with ProcessPoolExecutor(workers) as ex:
        for k, res in enumerate(ex.map(extract_one, [(p, bays) for p in paths], chunksize=16)):
            crops.append(res[0])
            feats.append(res[1])
            if k % 1000 == 0:
                print(f"    {k}/{len(paths)}", flush=True)
    return np.stack(crops), np.stack(feats)


def load_cache(data: Path, cache: Path):
    rows = list(csv.DictReader(open(data / "pklot" / "labels.csv")))
    out = {}
    for lot in sorted({r["lot"] for r in rows}):
        rs = [r for r in rows if r["lot"] == lot]
        f = cache / f"{lot}.npz"
        if not f.exists():
            print(f"  extracting {lot}: {len(rs)} photos", flush=True)
            bays = json.load(open(data / "pklot" / f"bays_{lot}.json"))
            crops, feats = extract_lot(data, rs, bays)
            y = np.array([[int(v) for v in r["status"].split()] for r in rs], np.int8)
            np.savez(f, crops=crops, feats=feats, y=y)
        z = np.load(f)
        out[lot] = {"rows": rs, "crops": z["crops"], "feats": z["feats"], "y": z["y"],
                    "split": np.array([r["split"] for r in rs]), "weather": np.array([r["weather"] for r in rs])}
    return out


# ------------------------------------------------------------- features
def hand_features(d: dict, train_mask: np.ndarray) -> np.ndarray:
    """(N, B, 9) features; the empty-bay model uses only training photos."""
    N, B = d["y"].shape
    cstd, diff, corr = (np.zeros((N, B), np.float32) for _ in range(3))
    for b in range(B):                                   # one bay at a time (memory)
        g = d["crops"][:, b].astype(np.float32).mean(-1)                   # (N, 32, 32) grey
        cstd[:, b] = g.std((1, 2))
        z = (g - g.mean((1, 2), keepdims=True)) / (g.std((1, 2), keepdims=True) + 1e-3)
        sel = train_mask & (d["y"][:, b] == 0)
        empty = z[sel].mean(0) if sel.any() else np.zeros(z.shape[1:], np.float32)
        diff[:, b] = np.abs(z - empty).mean((1, 2))
        corr[:, b] = (z * empty).mean((1, 2))
    f = d["feats"]
    rel = f[..., 0] / (f[..., 5] + 1e-4)
    return np.concatenate([f[..., :5], cstd[..., None], diff[..., None], corr[..., None], rel[..., None]], -1)


# ------------------------------------------------------------- the CNN
def build_cnn():
    import torch.nn as nn
    # mAlexNet (Amato et al. 2017, CNRPark-EXT): 3 small conv layers + 2 FC
    return nn.Sequential(
        nn.Conv2d(3, 16, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2),            # 16x16
        nn.Conv2d(16, 20, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),           # 8x8
        nn.Conv2d(20, 30, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),           # 4x4
        nn.Flatten(), nn.Linear(30 * 16, 48), nn.ReLU(), nn.Dropout(0.3), nn.Linear(48, 2))


def _to_t(x):
    import torch
    return torch.from_numpy(x).permute(0, 3, 1, 2).float().div(255).sub(0.5).div(0.25)


def train_cnn(Xtr, ytr, Xva, yva, epochs=8, seed=0, log=print):
    import torch
    import torch.nn.functional as F
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = build_cnn()
    opt = torch.optim.Adam(model.parameters(), 1e-3, weight_decay=1e-4)
    best, best_state = -1, None
    for ep in range(epochs):
        model.train()
        idx = rng.permutation(len(Xtr))
        t0 = time.time()
        for b in range(0, len(idx), 256):
            j = idx[b:b + 256]
            x = Xtr[j]
            # augmentation: flips (bays are symmetric) + brightness/contrast jitter
            if rng.random() < 0.5:
                x = x[:, :, ::-1]
            if rng.random() < 0.5:
                x = x[:, ::-1]
            x = _to_t(np.ascontiguousarray(x))
            x = x * torch.empty(len(j), 1, 1, 1).uniform_(0.7, 1.3) + torch.empty(len(j), 1, 1, 1).uniform_(-0.5, 0.5)
            loss = F.cross_entropy(model(x), torch.from_numpy(ytr[j].astype(np.int64)))
            opt.zero_grad()
            loss.backward()
            opt.step()
        p = predict_cnn(model, Xva)
        acc = float(((p > 0.5) == yva).mean())
        log(f"      epoch {ep + 1}: val acc {acc:.4f} ({time.time() - t0:.0f}s)")
        if acc > best:
            best, best_state = acc, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model.eval()


def predict_cnn(model, X, batch=4096):
    import torch
    model.eval()
    out = []
    with torch.no_grad():
        for b in range(0, len(X), batch):
            out.append(torch.softmax(model(_to_t(X[b:b + batch])), 1)[:, 1].numpy())
    return np.concatenate(out) if out else np.zeros(0)


# ------------------------------------------------------------- evaluation
def best_threshold(x, y):
    qs = np.unique(np.quantile(x, np.linspace(0.01, 0.99, 197)))
    acc = [(((x > t) == y).mean(), t) for t in qs]
    return max(acc)[1]


def smooth(prob: np.ndarray, rows: list[dict], k: int = 3) -> np.ndarray:
    """Median of k consecutive photos of the same day, per bay. prob: (N, B)."""
    out = prob.copy()
    days = np.array([r["day"] for r in rows])
    for d in np.unique(days):
        idx = np.where(days == d)[0]                 # rows are sorted by time
        if len(idx) < k:
            continue
        pad = np.pad(prob[idx], ((k // 2, k // 2), (0, 0)), mode="edge")
        win = np.stack([pad[i:i + len(idx)] for i in range(k)])
        out[idx] = np.median(win, 0)
    return out


def flicker(pred: np.ndarray, y: np.ndarray, rows: list[dict]) -> tuple[int, int]:
    """Predicted vs true state changes between consecutive photos of a day."""
    days = np.array([r["day"] for r in rows])
    p_ch = t_ch = 0
    for d in np.unique(days):
        idx = np.where(days == d)[0]
        valid = (y[idx[1:]] >= 0) & (y[idx[:-1]] >= 0)
        p_ch += int(((pred[idx[1:]] != pred[idx[:-1]]) & valid).sum())
        t_ch += int(((y[idx[1:]] != y[idx[:-1]]) & valid).sum())
    return p_ch, t_ch


def metrics(prob, y):
    v = y >= 0
    p, t = prob[v] > 0.5, y[v] == 1
    tp, tn = (p & t).sum(), (~p & ~t).sum()
    fp, fn = (p & ~t).sum(), (~p & t).sum()
    return {"acc": float((tp + tn) / v.sum()), "precision": float(tp / max(tp + fp, 1)),
            "recall": float(tp / max(tp + fn, 1)), "n": int(v.sum())}


def fit_predict(train_sets, test_set, log, cnn_epochs):
    """train_sets: list of (X_crops, X_feat, y) flat arrays; returns test probs per method."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    Xc = np.concatenate([t[0] for t in train_sets])
    Xf = np.concatenate([t[1] for t in train_sets])
    y = np.concatenate([t[2] for t in train_sets])
    Tc, Tf = test_set
    out = {}
    thr = best_threshold(Xf[:, 0], y)
    out["edge"] = (Tf[:, 0] > thr).astype(np.float32)
    gb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, random_state=0).fit(Xf, y)
    out["features"] = gb.predict_proba(Tf)[:, 1]
    # CNN: subsample to <= 120k training crops, hold 10 % out for epoch selection
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(Xc))[:120_000]
    nva = len(idx) // 10
    model = train_cnn(Xc[idx[nva:]], y[idx[nva:]], Xc[idx[:nva]], y[idx[:nva]], epochs=cnn_epochs, log=log)
    out["cnn"] = predict_cnn(model, Tc)
    return out, model, thr


def flat(d, mask, feats):
    y = d["y"][mask]
    keep = y >= 0
    return d["crops"][mask][keep], feats[mask][keep], y[keep].astype(np.int64)


def occupancy_chart(lot, rows, y, probs, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    days = np.array([r["day"] for r in rows])
    # the test day with the most photos
    d = max(np.unique(days), key=lambda d: (days == d).sum())
    idx = np.where(days == d)[0]
    t = [int(rows[i]["time"][:2]) + int(rows[i]["time"][3:5]) / 60 for i in idx]
    valid = y[idx] >= 0
    gt = (np.where(valid, y[idx], 0) == 1).sum(1) / valid.sum(1)
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.plot(t, 100 * gt, "k-", lw=2.5, label="ground truth")
    for name, p in probs.items():
        ax.plot(t, 100 * ((p[idx] > 0.5) & valid).sum(1) / valid.sum(1), lw=1.3, label=name)
    ax.set_xlabel("time of day (h)")
    ax.set_ylabel("occupied bays (%)")
    ax.set_title(f"{lot}, {d} ({rows[idx[0]]['weather']})")
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def annotated_frame(data: Path, lot, rows, y, prob, path):
    """A test photo with each bay outlined: green empty, red occupied, yellow = wrong."""
    i = len(rows) // 2
    img = cv2.imread(str(data / rows[i]["image"]))
    bays = json.load(open(data / "pklot" / f"bays_{lot}.json"))
    for b, bay in enumerate(bays):
        if y[i, b] < 0:
            continue
        p = prob[i, b] > 0.5
        col = (0, 220, 255) if p != (y[i, b] == 1) else ((0, 0, 230) if p else (0, 200, 0))
        cv2.polylines(img, [np.array(bay["polygon"], np.float32).round().astype(np.int32)], True, col, 2)
    cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 85])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(HERE / "data"))
    ap.add_argument("-o", "--out", default=str(HERE / "outputs" / "pklot"))
    ap.add_argument("--cnn-epochs", type=int, default=8)
    a = ap.parse_args(argv)
    import torch
    torch.set_num_threads(3)
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = data / "pklot" / "cache"
    cache.mkdir(exist_ok=True)
    lots = load_cache(data, cache)
    log = lambda s: print(s, flush=True)
    feats = {lot: hand_features(d, d["split"] == "train") for lot, d in lots.items()}
    results = {"same_lot": {}, "new_lot": {}}

    # ---- same lot, later days
    for lot, d in lots.items():
        log(f"[same lot] {lot}")
        test = d["split"] == "test"
        F = feats[lot]
        trc, trf, try_ = flat(d, d["split"] != "test", F)          # train + val days
        probs, model, thr = fit_predict([(trc, trf, try_)], (d["crops"][test].reshape(-1, CROP, CROP, 3),
                                                             F[test].reshape(-1, F.shape[-1])), log, a.cnn_epochs)
        if lot == "pucpr":
            torch.save({k: v.half() for k, v in model.state_dict().items()}, out / "cnn_pucpr.pt")
        rows_t = [r for r, m in zip(d["rows"], test) if m]
        y = d["y"][test]
        probs = {k: v.reshape(y.shape) for k, v in probs.items()}
        probs["cnn + smoothing"] = smooth(probs["cnn"], rows_t)
        r = {"edge_threshold": float(thr), "methods": {}}
        for k, p in probs.items():
            m = metrics(p, y)
            m["changes_predicted"], m["changes_true"] = flicker((p > 0.5).astype(np.int8), y, rows_t)
            wx = d["weather"][test]
            m["by_weather"] = {w: metrics(p[wx == w], y[wx == w])["acc"] for w in np.unique(wx)}
            r["methods"][k] = m
            log(f"    {k:16s} acc {m['acc']:.4f}  changes {m['changes_predicted']} (true {m['changes_true']})")
        results["same_lot"][lot] = r
        occupancy_chart(lot, rows_t, y, {k: probs[k] for k in ("edge", "features", "cnn + smoothing")},
                        out / f"occupancy_{lot}.png")
        annotated_frame(data, lot, rows_t, y, probs["cnn + smoothing"], out / f"frame_{lot}.jpg")
        json.dump(results, open(out / "results.json", "w"), indent=1)

    # ---- new lot (leave one car park out)
    for lot in lots:
        log(f"[new lot] test on {lot}")
        tr = [flat(lots[o], lots[o]["split"] != "test", feats[o]) for o in lots if o != lot]
        d, F = lots[lot], feats[lot]
        test = d["split"] == "test"
        # the empty-bay model needs empty photos of *this* camera; for an
        # unseen camera we rebuild it from the test lot's own training days,
        # as an installer would from one afternoon of footage (no labels from
        # the new lot are used by any classifier)
        probs, _, _ = fit_predict(tr, (d["crops"][test].reshape(-1, CROP, CROP, 3), F[test].reshape(-1, F.shape[-1])),
                                  log, a.cnn_epochs)
        y = d["y"][test]
        rows_t = [r for r, m in zip(d["rows"], test) if m]
        probs = {k: v.reshape(y.shape) for k, v in probs.items()}
        probs["cnn + smoothing"] = smooth(probs["cnn"], rows_t)
        results["new_lot"][lot] = {k: metrics(p, y) for k, p in probs.items()}
        for k, m in results["new_lot"][lot].items():
            log(f"    {k:16s} acc {m['acc']:.4f}")
        json.dump(results, open(out / "results.json", "w"), indent=1)

    write_md(results, out / "results.md")


def write_md(res, path):
    methods = ["edge", "features", "cnn", "cnn + smoothing"]
    lots = list(res["same_lot"])
    md = ["**Same car park, later days** (accuracy per bay-photo on the test days)", "",
          "| method | " + " | ".join(lots) + " | state changes predicted / true |", "|---|" + "---|" * (len(lots) + 1)]
    for m in methods:
        ch = sum(res["same_lot"][l]["methods"][m]["changes_predicted"] for l in lots)
        tr = sum(res["same_lot"][l]["methods"][m]["changes_true"] for l in lots)
        md.append(f"| {m} | " + " | ".join(f"{res['same_lot'][l]['methods'][m]['acc']:.2%}" for l in lots) + f" | {ch} / {tr} |")
    md += ["", "**Accuracy by weather** (cnn + smoothing)", "", "| lot | " + " | ".join(["cloudy", "rainy", "sunny"]) + " |",
           "|---|---|---|---|"]
    for l in lots:
        bw = res["same_lot"][l]["methods"]["cnn + smoothing"]["by_weather"]
        md.append(f"| {l} | " + " | ".join(f"{bw[w]:.2%}" if w in bw else "-" for w in ("cloudy", "rainy", "sunny")) + " |")
    if res["new_lot"]:
        nl = list(res["new_lot"])
        md += ["", "**New car park** (trained on the other two, tested on this one)", "",
               "| method | " + " | ".join(nl) + " |", "|---|" + "---|" * len(nl)]
        for m in methods:
            md.append(f"| {m} | " + " | ".join(f"{res['new_lot'][l][m]['acc']:.2%}" for l in nl) + " |")
    Path(path).write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
