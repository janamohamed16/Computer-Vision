"""Is this bubble marked? Tested on real scanned ballot bubbles (UConn VoterCenter).

    python get_data.py                         # bubble crops -> data/uconn
    python bubbles.py -o outputs/bubbles       # all deciders, train on TRAIN, report on VAL

The decision "marked / not marked" is the heart of `grader.py`. Real exam
sheets with labels could not be downloaded automatically, so this tests that
decision on the UConn "Voting Bubbles with Marginal Marks" dataset (UConn
Voter Center 2026, BSD-4-Clause): 40x50 grey crops of oval bubbles cut from
real Connecticut ballots, printed and scanned again ("post-print", HP
LaserJet + Fujitsu fi-7160). Labels follow election rules:

  empty            0      filled (real voters)   1
  pen rest (dot)   0      check                  1
  cross            1      straight scribble      1      random scribble  1

The marginal marks (pen rest, check, cross, scribbles) were drawn onto blank
bubbles synthetically before printing; the empty and filled bubbles are real.
Train: 42,679 crops; test: the separate validation set, 10,652 crops.

Deciders:
  fill-ratio (fixed)   grader.py's rule as shipped: interior darkness relative
                       to the paper >= 0.45 means marked (0.15..0.45 = flag)
  fill-ratio (tuned)   same measure, threshold chosen on TRAIN
  features + GBM       10 hand features (fill ratio, ink coverage inside /
                       on / outside the oval, darkest percentiles, stroke
                       edges, paper level) -> gradient boosting
  CNN                  a 4-layer CNN on the 40x50 crop
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import cv2
import numpy as np

from grader import FAINT, FILLED

DATA = HERE / "data" / "uconn"
TYPES = ["empty", "filled", "pen rest", "check", "cross", "straight scribble", "random scribble"]
H, W = 40, 50


def load(split):
    import torch
    name = {"train": "train_Combined_Grayscale_scanned_bubbles.pt", "val": "val_Combined_Grayscale_scanned_bubbles.pt"}[split]
    d = torch.load(DATA / "postprint" / name, map_location="cpu", weights_only=True)   # plain tensors only
    # the files use two key spellings: data / binary_labels / original_labels, or xData / yDataBinary / yDataOriginal
    x = d.get("data", d.get("xData"))
    yb = d.get("binary_labels", d.get("yDataBinary"))
    yo = d.get("original_labels", d.get("yDataOriginal"))
    x = (x[:, 0].numpy() * 255).round().astype(np.uint8)
    return x, yb.numpy().astype(np.int64), yo.numpy().astype(np.int64)


def _masks():
    yy, xx = np.mgrid[:H, :W]
    e = ((xx - (W - 1) / 2) / 20.0) ** 2 + ((yy - (H - 1) / 2) / 13.0) ** 2       # the printed oval
    inner = e < 0.65 ** 2
    ring = (e > 0.8) & (e < 1.25)
    border = np.zeros((H, W), bool)
    border[:3], border[-3:], border[:, :3], border[:, -3:] = True, True, True, True
    outside = (e > 1.4) & ~border
    return inner, ring, outside, border


INNER, RING, OUTSIDE, BORDER = _masks()


def fill_ratio(x):
    """grader.fill_ratio on a crop: (paper - mean interior) / paper, clipped to 0..1."""
    paper = np.median(x[:, BORDER], 1).astype(np.float64)
    ink = x[:, INNER].mean(1)
    return np.clip((paper - ink) / np.maximum(paper, 1), 0, 1)


def features(x):
    xf = x.astype(np.float64)
    paper = np.median(xf[:, BORDER], 1)
    dark = xf < (paper[:, None, None] * 0.6)
    g = np.stack([cv2.Canny(i, 50, 150) > 0 for i in x])
    return np.c_[fill_ratio(x),
                 dark[:, INNER].mean(1), dark[:, RING].mean(1), dark[:, OUTSIDE].mean(1),
                 np.percentile(xf[:, INNER], 5, axis=1) / np.maximum(paper, 1),
                 np.percentile(xf[:, INNER], 25, axis=1) / np.maximum(paper, 1),
                 xf[:, INNER].std(1) / np.maximum(paper, 1),
                 g[:, INNER].mean(1), g[:, OUTSIDE].mean(1), paper / 255]


def best_threshold(v, y):
    ts = np.unique(np.quantile(v, np.linspace(0.01, 0.99, 197)))
    return float(max(ts, key=lambda t: ((v >= t) == y).mean()))


def train_cnn(x, y, xv, epochs=6, seed=0, log=print):
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
                        nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
                        nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
                        nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                        nn.Dropout(0.2), nn.Linear(64, 2))
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=epochs * ((len(x) + 127) // 128))
    T = lambda a: torch.from_numpy(a.astype(np.float32)[:, None] / 255.0)
    for ep in range(epochs):
        net.train()
        t0, idx = time.time(), rng.permutation(len(x))
        for b in range(0, len(idx), 128):
            j = idx[b:b + 128]
            xb = x[j]
            if rng.random() < 0.5:
                xb = xb[:, :, ::-1]
            if rng.random() < 0.5:
                xb = xb[:, ::-1]
            xb = T(np.ascontiguousarray(xb)) * torch.empty(len(j), 1, 1, 1).uniform_(0.8, 1.2)
            loss = nn.functional.cross_entropy(net(xb), torch.from_numpy(y[j]))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        log(f"  cnn epoch {ep + 1}: loss {float(loss):.3f} ({time.time() - t0:.0f}s)")
    net.eval()
    with torch.no_grad():
        p = torch.cat([torch.softmax(net(T(xv[b:b + 2048])), 1)[:, 1] for b in range(0, len(xv), 2048)]).numpy()
    return net, p


def main(argv=None):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-o", "--out", default=str(HERE / "outputs" / "bubbles"))
    ap.add_argument("--epochs", type=int, default=6)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    xt, yt, ot = load("train")
    xv, yv, ov = load("val")
    print(f"train {len(xt)}, val {len(xv)}")
    preds, scores = {}, {}
    fr_t, fr_v = fill_ratio(xt), fill_ratio(xv)
    preds["fill-ratio (fixed 0.45)"] = (fr_v >= FILLED).astype(int)
    t = best_threshold(fr_t, yt)
    preds[f"fill-ratio (tuned {t:.2f})"] = (fr_v >= t).astype(int)
    scores["fill-ratio"] = fr_v
    Ft, Fv = features(xt), features(xv)
    gb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, random_state=0).fit(Ft, yt)
    scores["features + GBM"] = gb.predict_proba(Fv)[:, 1]
    preds["features + GBM"] = (scores["features + GBM"] >= 0.5).astype(int)
    net, p = train_cnn(xt, yt, xv, a.epochs)
    import torch
    torch.save({k: v.half() for k, v in net.state_dict().items()}, out / "bubble_cnn.pt")
    scores["CNN"], preds["CNN"] = p, (p >= 0.5).astype(int)

    res = {"train": int(len(xt)), "val": int(len(xv)), "methods": {}}
    for name, pr in preds.items():
        key = "CNN" if name == "CNN" else "features + GBM" if name.startswith("features") else "fill-ratio"
        r = {"accuracy": float((pr == yv).mean()),
             "per_type": {TYPES[c]: float((pr[ov == c] == yv[ov == c]).mean()) for c in range(len(TYPES))},
             "auc": float(roc_auc_score(yv, scores[key]))}
        res["methods"][name] = r
    # the review flag of grader.py: fill ratio in [FAINT, FILLED) goes to a human
    flag = (fr_v >= FAINT) & (fr_v < FILLED)
    sure = ~flag
    res["fixed_rule_with_review_flag"] = {
        "flagged_share": float(flag.mean()),
        "accuracy_on_unflagged": float(((fr_v >= FILLED).astype(int)[sure] == yv[sure]).mean()),
        "flagged_share_per_type": {TYPES[c]: float(flag[ov == c].mean()) for c in range(len(TYPES))}}
    json.dump(res, open(out / "results.json", "w"), indent=1)

    md = [f"Real scanned ballot bubbles: trained on {len(xt):,} crops, tested on the separate {len(xv):,}.", "",
          "| decider | accuracy | AUC | " + " | ".join(TYPES) + " |", "|---" * (3 + len(TYPES)) + "|"]
    for name, r in res["methods"].items():
        md.append(f"| {name} | {r['accuracy']:.1%} | {r['auc']:.3f} | "
                  + " | ".join(f"{r['per_type'][t]:.1%}" for t in TYPES) + " |")
    f = res["fixed_rule_with_review_flag"]
    md += ["", f"grader.py's review flag (fill ratio between {FAINT} and {FILLED}) sends {f['flagged_share']:.1%} "
           f"of bubbles to a human; on the rest the fixed rule is {f['accuracy_on_unflagged']:.1%} right. Flagged share per type: "
           + ", ".join(f"{t} {v:.0%}" for t, v in f["flagged_share_per_type"].items()) + "."]
    (out / "results.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))

    # figures: fill-ratio distribution per type, and errors of the CNN
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for c in range(len(TYPES)):
        ax.hist(fr_v[ov == c], bins=np.linspace(0, 1, 51), histtype="step", lw=1.5, density=True, label=TYPES[c])
    for t_, s in ((FAINT, ":"), (FILLED, "--")):
        ax.axvline(t_, color="k", ls=s, lw=1)
    ax.set_xlabel("fill ratio (interior darkness vs paper)")
    ax.set_ylabel("density")
    ax.set_title("Fill ratio per mark type (test). Dotted / dashed: grader.py's flag / mark thresholds", fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "fill_ratio_by_type.png", dpi=130)
    plt.close(fig)
    rows = []
    for c in range(len(TYPES)):
        i = np.where(ov == c)[0][:8]
        rows.append(np.hstack([cv2.copyMakeBorder(xv[j], 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=255) for j in i]))
    grid = cv2.resize(np.vstack(rows), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(str(out / "examples_by_type.png"), grid)
    wrong = np.where(preds["CNN"] != yv)[0][:16]
    if len(wrong):
        tiles = [cv2.copyMakeBorder(xv[j], 2, 12, 2, 2, cv2.BORDER_CONSTANT, value=255) for j in wrong]
        for k, j in enumerate(wrong):
            cv2.putText(tiles[k], TYPES[ov[j]][:9], (1, H + 11), cv2.FONT_HERSHEY_PLAIN, 0.6, 0, 1)
        cv2.imwrite(str(out / "cnn_errors.png"), cv2.resize(np.hstack(tiles), None, fx=2, fy=2,
                                                            interpolation=cv2.INTER_NEAREST))


if __name__ == "__main__":
    main()
