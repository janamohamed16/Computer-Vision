"""Sapota fruit grading on real photos: measured size + spoilage.

    python get_data.py                         # 6,010 photos + fruit-grouped split -> data/
    python sapota.py measure                   # segment every photo, measure it -> data/features.csv
    python sapota.py eval -o outputs/sapota    # graders compared on the TEST split
    python sapota.py photo.jpg                 # grade one photo

Dataset: Bhatt & Joshi 2025, "Sapota fruit dataset" (Data in Brief), 4 grades:
Large / Medium / Small / Spoiled. Every photo is taken on the same rig (fixed
camera height and distance, plain background), so the fruit's size in pixels
is proportional to its real size. There is no marker in these photos, so the
sizes are reported in pixels; `sizer.py` gives millimetres when a marker of
known size is in the photo.

Graders compared (all fit on TRAIN, thresholds chosen on VAL, reported on TEST):
  1. size rule       - equivalent diameter of the segmented fruit, two cut-offs
                       (Small | Medium | Large); cannot detect spoilage.
  2. cascade         - a spoilage detector on colour / texture features
                       (logistic regression), then the size rule.
  3. features + GBM  - gradient boosting on all hand-made shape + colour features.
  4. CNN             - ResNet-18 fine-tuned on the photos (train.py).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import cv2
import numpy as np

CLASSES = ["Large", "Medium", "Small", "Spoiled"]
SIZE_CLASSES = ["Small", "Medium", "Large"]          # ascending diameter
DATA = HERE / "data"


# ---------------------------------------------------------------- segmentation
def segment(bgr: np.ndarray) -> np.ndarray | None:
    """Binary mask of the fruit.

    The background (wall and table) is grey-white, the fruit is saturated
    (yellow-brown), so Otsu's threshold on saturation separates them. The
    shadow under the fruit is grey, so it stays out. The largest blob is the
    fruit; its holes (light spots on the skin) are filled.
    """
    s = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[..., 1]
    t, _ = cv2.threshold(cv2.GaussianBlur(s, (5, 5), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = (s > max(t, 40)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return None
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    cs, _ = cv2.findContours((lab == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = np.zeros_like(m)
    cv2.drawContours(out, cs, -1, 1, -1)
    return out


SHAPE = ["area_px", "eq_diam_px", "major_px", "minor_px", "elongation", "solidity", "height_px", "width_px"]
COLOUR = ["L_mean", "a_mean", "b_mean", "L_std", "a_std", "b_std", "dark_frac", "brown_frac", "edge_density",
          "hue_mean", "sat_mean"]
FEATURES = SHAPE + COLOUR


def measure(bgr: np.ndarray, mask: np.ndarray | None = None) -> dict | None:
    """Shape (pixels) and skin colour / texture features of the fruit."""
    m = segment(bgr) if mask is None else mask
    if m is None or m.sum() < 50:
        return None
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=cv2.contourArea)
    area = float(m.sum())
    (_, _), (a1, a2), _ = cv2.fitEllipse(c) if len(c) >= 5 else ((0, 0), (1, 1), 0)
    major, minor = max(a1, a2), min(a1, a2)
    x, y, w, h = cv2.boundingRect(c)
    hull = cv2.contourArea(cv2.convexHull(c))
    inner = cv2.erode(m, np.ones((5, 5), np.uint8)) > 0       # skin only, no rim
    if inner.sum() < 20:
        inner = m > 0
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    L, A, B = (lab[..., i][inner] for i in range(3))
    Lmed = np.median(L)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 40, 100) > 0
    return {
        "area_px": area, "eq_diam_px": float(np.sqrt(4 * area / np.pi)),
        "major_px": float(major), "minor_px": float(minor), "elongation": float(major / max(minor, 1)),
        "solidity": float(area / max(hull, 1)), "height_px": float(h), "width_px": float(w),
        "L_mean": float(L.mean()), "a_mean": float(A.mean()), "b_mean": float(B.mean()),
        "L_std": float(L.std()), "a_std": float(A.std()), "b_std": float(B.std()),
        "dark_frac": float((L < Lmed - 25).mean()),                  # dark rot / bruise patches
        "brown_frac": float(((A > 140) & (B < 150)).mean()),         # reddish-brown, low yellow
        "edge_density": float(edges[inner].mean()),                 # cracks, wrinkles
        "hue_mean": float(hsv[..., 0][inner].mean()), "sat_mean": float(hsv[..., 1][inner].mean()),
    }


# ---------------------------------------------------------------- data helpers
def read_rows(path=DATA / "split.csv"):
    rows = list(csv.DictReader(open(path)))
    for r in rows:
        r["path"] = str(Path(path).parent / r["path"])
    return rows


def cmd_measure(a):
    rows = read_rows()
    out, bad = [], 0
    for k, r in enumerate(rows):
        f = measure(cv2.imread(r["path"]))
        if f is None:
            bad += 1
            f = {n: np.nan for n in FEATURES}
        out.append({"path": Path(r["path"]).relative_to(DATA).as_posix(), "label": r["label"],
                    "split": r["split"], "group": r["group"], **f})
        if k % 1000 == 0:
            print(f"{k}/{len(rows)}", flush=True)
    with open(DATA / "features.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    print(f"measured {len(out)} photos, segmentation failed on {bad}")


def masked_crop(bgr, m, size: int = 112):
    """Fixed-size window centred on the fruit, background replaced by grey.

    The window is NOT resized to the fruit, so the fruit keeps its size in
    pixels (size is the label); the background, which differs between photo
    sessions, is hidden.
    """
    ys, xs = np.nonzero(m)
    cy, cx = int(ys.mean()), int(xs.mean())
    h = size // 2
    pad = cv2.copyMakeBorder(bgr, h, h, h, h, cv2.BORDER_CONSTANT, value=(128, 128, 128))
    mp = cv2.copyMakeBorder(m, h, h, h, h, cv2.BORDER_CONSTANT, value=0)
    win, mw = pad[cy:cy + size, cx:cx + size].copy(), mp[cy:cy + size, cx:cx + size]
    win[mw == 0] = 128
    return win


def cmd_crops(a):
    """data/masked/*.png + data/split_masked.csv for the background-free CNN."""
    rows = read_rows()
    (DATA / "masked").mkdir(exist_ok=True)
    out = []
    for r in rows:
        img = cv2.imread(r["path"])
        m = segment(img)
        name = "masked/" + Path(r["path"]).stem + ".png"
        cv2.imwrite(str(DATA / name), masked_crop(img, m) if m is not None else cv2.resize(img, (112, 112)))
        out.append({**r, "path": name})
    with open(DATA / "split_masked.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, ["path", "label", "split", "group"])
        w.writeheader()
        w.writerows(out)
    print(f"{len(out)} masked crops")


def background_features(bgr):
    """Mean Lab colour of the four 30x30 corners: wall and table only."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    return np.concatenate([lab[:30, :30].mean((0, 1)), lab[:30, -30:].mean((0, 1)),
                           lab[-30:, :30].mean((0, 1)), lab[-30:, -30:].mean((0, 1))])


def load_features():
    rows = list(csv.DictReader(open(DATA / "features.csv")))
    X = np.array([[float(r[f]) for f in FEATURES] for r in rows])
    X = np.where(np.isnan(X), np.nanmedian(X, 0), X)       # failed segmentations
    y = np.array([CLASSES.index(r["label"]) for r in rows])
    s = np.array([r["split"] for r in rows])
    g = np.array([r["group"] for r in rows])
    return rows, X, y, s, g


# ---------------------------------------------------------------- graders
class SizeRule:
    """Two cut-offs on the equivalent diameter, chosen to maximise accuracy."""

    def fit(self, d, y_size):
        cand = np.unique(np.percentile(d, np.linspace(1, 99, 197)).round(2))
        best = (-1, 0, 0)
        for t1 in cand:
            for t2 in cand[cand > t1]:
                pred = np.where(d < t1, 0, np.where(d < t2, 1, 2))
                acc = (pred == y_size).mean()
                if acc > best[0]:
                    best = (acc, t1, t2)
        _, self.t1, self.t2 = best
        return self

    def predict(self, d):
        return np.where(d < self.t1, 0, np.where(d < self.t2, 1, 2))


def size_to_cls(p):        # 0 Small 1 Medium 2 Large -> CLASSES index
    return np.array([CLASSES.index(SIZE_CLASSES[i]) for i in p])


def cls_to_size(y):
    return np.array([SIZE_CLASSES.index(CLASSES[i]) for i in y])


def report(y, p, names=CLASSES):
    from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
    return {"accuracy": float((y == p).mean()), "balanced_accuracy": float(balanced_accuracy_score(y, p)),
            "macro_f1": float(f1_score(y, p, average="macro")),
            "per_class_recall": {n: float((p[y == i] == i).mean()) for i, n in enumerate(names) if (y == i).any()},
            "confusion_matrix": confusion_matrix(y, p, labels=range(len(names))).tolist()}


def plot_cm(cm, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm[i].sum() / 2 else "black")
    ax.set_xticks(range(len(CLASSES)), CLASSES)
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def cmd_eval(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, X, y, s, g = load_features()
    tr, va, te = s == "train", s == "val", s == "test"
    d = X[:, FEATURES.index("eq_diam_px")]
    spoiled = CLASSES.index("Spoiled")
    res = {"split_sizes": {k: int((s == k).sum()) for k in ("train", "val", "test")},
           "groups": {k: int(len(set(g[s == k]))) for k in ("train", "val", "test")}}

    # 1. size rule on good fruit only, then applied to everything
    good_tr = tr & (y != spoiled)
    rule = SizeRule().fit(d[good_tr], cls_to_size(y[good_tr]))
    p_rule = size_to_cls(rule.predict(d))
    good_te = te & (y != spoiled)
    res["size_rule"] = {"cutoffs_px": [float(rule.t1), float(rule.t2)],
                        "test_all_4_classes": report(y[te], p_rule[te]),
                        "test_good_fruit_only": report(cls_to_size(y[good_te]), cls_to_size(p_rule[good_te]),
                                                       SIZE_CLASSES)}

    # 2. cascade: spoilage detector (colour/texture only) then the size rule
    ci = [FEATURES.index(f) for f in COLOUR + ["solidity", "elongation"]]
    spo = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
    spo.fit(X[tr][:, ci], y[tr] == spoiled)
    ps = spo.predict_proba(X[:, ci])[:, 1]
    ths = np.linspace(0.05, 0.95, 91)
    yv = y[va] == spoiled
    ba = [((ps[va] >= t)[yv].mean() + (ps[va] < t)[~yv].mean()) / 2 for t in ths]
    t_sp = float(ths[int(np.argmax(ba))])
    p_cas = np.where(ps >= t_sp, spoiled, p_rule)
    from sklearn.metrics import roc_auc_score
    res["cascade"] = {"spoilage_threshold": t_sp,
                      "spoilage_auc_test": float(roc_auc_score(y[te] == spoiled, ps[te])),
                      "spoilage_sensitivity_test": float((ps[te] >= t_sp)[y[te] == spoiled].mean()),
                      "spoilage_specificity_test": float((ps[te] < t_sp)[y[te] != spoiled].mean()),
                      "test": report(y[te], p_cas[te])}

    # 3. gradient boosting on all features
    gbm = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0)
    gbm.fit(X[tr], y[tr])
    p_gbm = gbm.predict(X)
    res["gbm"] = {"val": report(y[va], p_gbm[va])["accuracy"], "test": report(y[te], p_gbm[te])}
    # leakage check: the same GBM on a random (not fruit-grouped) split
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(y))
    rtr, rte = perm[: int(0.7 * len(y))], perm[int(0.85 * len(y)):]
    g2 = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(X[rtr], y[rtr])
    res["gbm_random_split_accuracy"] = float((g2.predict(X[rte]) == y[rte]).mean())

    # shortcut check: how much do the photo sessions give away?
    def gbm_on(F):
        m_ = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(F[tr], y[tr])
        return report(y[te], m_.predict(F[te]))
    bcache = DATA / "background_features.npy"
    if not bcache.exists():
        np.save(bcache, np.stack([background_features(cv2.imread(str(DATA / r["path"]))) for r in rows]))
    Bg = np.load(bcache)
    res["shortcut"] = {"background_only": gbm_on(Bg)["accuracy"],
                       "fruit_shape_only": gbm_on(X[:, :len(SHAPE)])["accuracy"],
                       "fruit_colour_only": gbm_on(X[:, len(SHAPE):])["accuracy"]}

    # 4. CNNs (from train.py), if trained: full photo, and fruit only (background masked)
    for key, folder in (("cnn", "cnn"), ("cnn_masked", "cnn_masked")):
        cnn_dir = HERE / "outputs" / folder
        if (cnn_dir / "report.json").exists():
            r = json.load(open(cnn_dir / "report.json"))
            res[key] = {k: r[k] for k in ("accuracy", "balanced_accuracy", "macro_f1", "confusion_matrix", "arch")}
            if "frozen_backbone_test" in r:
                res[key]["frozen_backbone_test"] = r["frozen_backbone_test"]

    json.dump(res, open(out / "results.json", "w"), indent=1)

    # ---- figures
    plot_cm(res["size_rule"]["test_all_4_classes"]["confusion_matrix"], "size rule (no spoilage check)", out / "cm_size_rule.png")
    plot_cm(res["cascade"]["test"]["confusion_matrix"], "spoilage detector + size rule", out / "cm_cascade.png")
    plot_cm(res["gbm"]["test"]["confusion_matrix"], "gradient boosting, hand features", out / "cm_gbm.png")
    if "cnn" in res:
        plot_cm(res["cnn"]["confusion_matrix"], f"CNN ({res['cnn']['arch']}), full photo", out / "cm_cnn.png")
    if "cnn_masked" in res:
        plot_cm(res["cnn_masked"]["confusion_matrix"], f"CNN ({res['cnn_masked']['arch']}), background hidden",
                out / "cm_cnn_masked.png")
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    bins = np.arange(np.floor(d.min()), np.ceil(d.max()) + 1, 1)
    for i, n in enumerate(CLASSES):
        ax.hist(d[tr & (y == i)], bins, alpha=0.55, label=n)
    for t in (rule.t1, rule.t2):
        ax.axvline(t, color="k", ls="--", lw=1)
    ax.set_xlabel("measured equivalent diameter (px, fixed rig)")
    ax.set_ylabel("photos (train)")
    ax.legend(fontsize=8)
    ax.set_title("Measured size per grade; dashed = learned cut-offs", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "diameter_by_grade.png", dpi=130)
    plt.close(fig)

    # segmentation / measurement examples from the test split
    tiles = []
    idx = np.where(te)[0]
    pick = [idx[y[idx] == c][k] for c in range(4) for k in (0, 7)]
    for i in pick:
        img = cv2.imread(str(DATA / rows[i]["path"]))
        img = draw(img, segment(img), f"{CLASSES[y[i]][0]}->{CLASSES[p_cas[i]][0]}")
        tiles.append(cv2.resize(img, (224, 224)))
    cv2.imwrite(str(out / "examples.jpg"), np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:])]),
                [cv2.IMWRITE_JPEG_QUALITY, 88])

    def line(name, r):
        return f"| {name} | {r['accuracy']:.3f} | {r['balanced_accuracy']:.3f} | {r['macro_f1']:.3f} |"
    md = [f"Test split: {res['split_sizes']['test']} photos of {res['groups']['test']} fruits "
          f"(no fruit appears in two splits).", "",
          "| grader | accuracy | balanced acc. | macro-F1 |", "|---|---|---|---|",
          line("size rule (2 cut-offs on diameter)", res["size_rule"]["test_all_4_classes"]),
          line("spoilage detector + size rule", res["cascade"]["test"]),
          line("gradient boosting, 19 hand features", res["gbm"]["test"])]
    if "cnn" in res:
        md.append(line(f"CNN ({res['cnn']['arch']}), full photo", res["cnn"]))
    if "cnn_masked" in res:
        md.append(line(f"CNN ({res['cnn_masked']['arch']}), background hidden", res["cnn_masked"]))
    sr = res["size_rule"]["test_good_fruit_only"]
    md += ["", f"Size rule on good fruit only (Small / Medium / Large): accuracy {sr['accuracy']:.3f}, "
           f"cut-offs {rule.t1:.1f} px and {rule.t2:.1f} px.",
           f"Spoilage detector: AUC {res['cascade']['spoilage_auc_test']:.3f}, sensitivity "
           f"{res['cascade']['spoilage_sensitivity_test']:.3f}, specificity {res['cascade']['spoilage_specificity_test']:.3f}.",
           f"Same gradient boosting on a random split (fruits leak across splits): "
           f"{res['gbm_random_split_accuracy']:.3f} vs {res['gbm']['test']['accuracy']:.3f} grouped.", "",
           "Shortcut check (gradient boosting, test accuracy): "
           f"background corners only {res['shortcut']['background_only']:.3f}, "
           f"fruit shape only {res['shortcut']['fruit_shape_only']:.3f}, "
           f"fruit colour only {res['shortcut']['fruit_colour_only']:.3f}."]
    (out / "results.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def draw(img, m, text=""):
    o = img.copy()
    if m is not None:
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(o, cs, -1, (0, 0, 255), 1)
        c = max(cs, key=cv2.contourArea)
        if len(c) >= 5:
            cv2.ellipse(o, cv2.fitEllipse(c), (0, 255, 0), 1)
        f = measure(img, m)
        cv2.putText(o, f"d={f['eq_diam_px']:.0f}px", (4, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    if text:
        cv2.putText(o, text, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    return o


def cmd_photo(a):
    img = cv2.imread(a.cmd)
    f = measure(img)
    if f is None:
        raise SystemExit("no fruit found")
    print(json.dumps({k: round(v, 3) for k, v in f.items()}, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", help="measure | crops | eval | path of a photo")
    ap.add_argument("-o", "--out", default=str(HERE / "outputs" / "sapota"))
    a = ap.parse_args(argv)
    {"measure": cmd_measure, "eval": cmd_eval, "crops": cmd_crops}.get(a.cmd, cmd_photo)(a)


if __name__ == "__main__":
    main()
