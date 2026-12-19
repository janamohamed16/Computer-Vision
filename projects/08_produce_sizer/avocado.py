"""Ripeness and days until spoiling, from one photo (Hass avocados).

    python get_data.py --avocado          # 'Hass' Avocado Ripening Photographic Dataset -> data/avocado
    python avocado.py -o outputs/avocado

Data: Xavier, Rodrigues & Silva (2024), "'Hass' Avocado Ripening Photographic
Dataset", Mendeley Data doi:10.17632/3xd9n945v8.1 (CC BY 4.0), the copy on
Hugging Face c2p-cmd/hass_avocado. 478 avocados were photographed EVERY DAY
(two opposite sides) in a light box until they spoiled, in three storage
groups: 10 C, 20 C and room temperature. Each photo has a ripening index:
1 underripe, 2 breaking, 3 ripe (first stage), 4 ripe (second stage, the end
of the shelf life), 5 overripe.

The Hugging Face copy holds 9,899 of the 14,710 photos: all of the 10 C group
(192 fruits, days 1-26) and the first 8 days of the 20 C group; the room-
temperature group is missing (the Mendeley original is behind a bot check).
So the days-left test is on the 10 C fruits; the stage test uses all photos.

Because every fruit is followed day by day, the true "days until it spoils"
of any photo is known: the day the fruit was first rated overripe (5) minus
the day of the photo. Fruits never rated 5 during the trial are left out of
the days-left test (their end is unknown); they still count for the stage.

Split: by FRUIT. 25% of the avocados of each storage group are test fruits;
no photo of them is used for training.

Methods (all on the same split):
  colour        Lab and hue statistics of the fruit pixels (white light box
                removed by a saturation / brightness mask), gradient boosting.
  CNN features  ImageNet ResNet-50 embedding of the fruit crop, logistic
                regression (stage) and gradient boosting (days left).
  stage lookup  predict the stage, then answer the median days left of that
                stage in the training fruits (what a grading table does).
A photo whose predicted stage is 5 (overripe) gets 0 days left.
Both sides of the fruit (photos a and b of one day) are averaged.

Shortcut removed: all fruits of one day were shot in the same light-box
session, and the light-box pixels alone tell the day to about 1.3 days, so
a model could read "days left" from the lighting instead of the fruit.
normalise() makes the box neutral grey and paints it out before any feature
is computed.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import cv2
import numpy as np

DATA = HERE / "data" / "avocado"
STAGES = {1: "underripe", 2: "breaking", 3: "ripe 1", 4: "ripe 2 (last good)", 5: "overripe"}


def table(data=DATA):
    import pandas as pd
    df = pd.read_excel(data / "Avocado Ripening Dataset.xlsx")
    df.columns = ["file", "time", "storage", "sample", "day", "stage"]
    img_dir = data / "Avocado Ripening Dataset"
    df["path"] = [str(img_dir / (f + ".jpg")) for f in df["file"]]
    df = df[[Path(p).exists() for p in df["path"]]].reset_index(drop=True)
    df["side"] = df["file"].str.split("_").str[3]
    end = df[df["stage"] == 5].groupby("sample")["day"].min()
    df["end_day"] = df["sample"].map(end)
    df["days_left"] = df["end_day"] - df["day"]
    return df


def fruit_mask(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = ((hsv[..., 1] > 45) | (hsv[..., 2] < 120)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return np.ones(img.shape[:2], bool)
    k = 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])
    m = (lab == k).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    m = np.zeros_like(m)
    cv2.drawContours(m, cs, -1, 1, -1)          # fill highlights inside the fruit
    return m.astype(bool)


BG = 200


def normalise(img):
    """Remove the photo session from the picture: scale the colours so the
    light box is neutral grey, then paint everything outside the fruit that
    grey. Without this the light-box pixels alone tell the day of the
    experiment to about 1.3 days, and so the days left (see the README)."""
    m = fruit_mask(img)
    ring = cv2.dilate(m.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
    bg = img[~ring].reshape(-1, 3).astype(np.float32)
    gain = BG / np.maximum(np.median(bg, 0), 1)
    out = np.clip(img.astype(np.float32) * gain, 0, 255).astype(np.uint8)
    keep = cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    out[~keep] = BG
    return out, m


def crop(img, m, size=224):
    ys, xs = np.where(m)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    c = max(y1 - y0, x1 - x0) // 2 + 10
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    pad = cv2.copyMakeBorder(img, c, c, c, c, cv2.BORDER_CONSTANT, value=(BG, BG, BG))
    return cv2.resize(pad[cy:cy + 2 * c, cx:cx + 2 * c], (size, size), interpolation=cv2.INTER_AREA)


def colour_features(img, m):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)[m]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[m]
    h = np.histogram(hsv[:, 0], 18, (0, 180))[0] / len(hsv)
    v = np.histogram(hsv[:, 2], 8, (0, 256))[0] / len(hsv)
    q = np.percentile(lab, [10, 50, 90], 0).ravel()
    return np.r_[lab.mean(0), lab.std(0), q, h, v]


def extract(df, cache):
    if cache.exists():
        z = np.load(cache)
        if len(z["files"]) == len(df) and (z["files"] == df["file"].values).all():
            return z["deep"], z["col"]
    import torch
    import torchvision
    torch.set_num_threads(4)
    net = torchvision.models.resnet50(weights="DEFAULT")
    net.fc = torch.nn.Identity()
    net.eval()
    mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    deep, col, batch = [], [], []

    def flush():
        with torch.no_grad():
            deep.append(net(torch.stack(batch)).numpy())
        batch.clear()
    for i, p in enumerate(df["path"]):
        img = cv2.resize(cv2.imread(p), (400, 400), interpolation=cv2.INTER_AREA)
        img, m = normalise(img)
        col.append(colour_features(img, m))
        c = crop(img, m)
        batch.append((torch.from_numpy(c[..., ::-1].copy()).permute(2, 0, 1).float() / 255 - mean) / std)
        if len(batch) == 64:
            flush()
        if i % 1000 == 0:
            print("features", i, "/", len(df), flush=True)
    if batch:
        flush()
    deep, col = np.concatenate(deep).astype(np.float32), np.array(col, np.float32)
    np.savez_compressed(cache, deep=deep, col=col, files=df["file"].values.astype(str))
    return deep, col


def split(df, frac=0.25, seed=0):
    rng = np.random.default_rng(seed)
    test = set()
    for g, d in df.groupby("storage"):
        s = np.array(sorted(d["sample"].unique()))
        test |= set(rng.choice(s, int(round(frac * len(s))), replace=False).tolist())
    return df["sample"].isin(test).values


def main(argv=None):
    from sklearn.decomposition import PCA
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("-o", "--out", default=str(HERE / "outputs" / "avocado"))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    df = table(Path(a.data))
    deep, col = extract(df, Path(a.data) / "features_v2.npz")
    te = split(df)
    tr = ~te
    pca = make_pipeline(StandardScaler(), PCA(128, random_state=0)).fit(deep[tr])
    D = pca.transform(deep)
    feats = {"colour": col, "CNN features": D, "colour + CNN features": np.c_[col, D]}
    y_stage = df["stage"].values
    # days left: 10 C fruits that reached "overripe" in the trial, photos up to that day
    known = (df["storage"] == "T10").values & (df["days_left"].fillna(-1).values >= 0)
    y_days = df["days_left"].fillna(0).values.astype(float)
    key = df["sample"].astype(str) + "_" + df["day"].astype(str)

    def per_day(v):
        """Average the two sides of the same fruit on the same day."""
        import pandas as pd
        return pd.Series(v, index=df.index).groupby(key.values).transform("mean").values

    res = {"photos": int(len(df)), "fruits": int(df["sample"].nunique()),
           "test_fruits": int(df.loc[te, "sample"].nunique()),
           "fruits_reaching_overripe": int(df.loc[df["end_day"].notna(), "sample"].nunique()),
           "photos_by_storage": df["storage"].value_counts().to_dict(),
           "stage_counts": df["stage"].value_counts().sort_index().to_dict()}
    rows = {}
    preds = {}
    for name, X in feats.items():
        if name.startswith("colour"):
            clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, random_state=0)
        else:
            clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.3))
        clf.fit(X[tr], y_stage[tr])
        P = clf.predict_proba(X)
        P = np.stack([per_day(P[:, j]) for j in range(P.shape[1])], 1)
        ps = clf.classes_[P.argmax(1)]
        reg = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.06, random_state=0, loss="absolute_error")
        reg.fit(X[tr & known], y_days[tr & known])
        pdays = np.clip(per_day(reg.predict(X)), 0, None)
        pdays[ps == 5] = 0          # rated overripe: no days left, whatever the regressor says
        preds[name] = (ps, pdays)
        rows[name] = score(ps, pdays, y_stage, y_days, te, known)
        print(name, rows[name], flush=True)
    # stage lookup with the best stage model
    best = "colour + CNN features"
    ps = preds[best][0]
    import pandas as pd
    look = pd.Series(y_days[tr & known]).groupby(y_stage[tr & known]).median()
    rows["stage lookup (CNN stage, median days)"] = score(ps, look.reindex(ps).values, y_stage, y_days, te, known)
    rows["reference: TRUE stage, median days"] = score(y_stage, look.reindex(y_stage).values, y_stage, y_days, te, known)
    day = df["day"].values.astype(float)[:, None]
    rd = HistGradientBoostingRegressor(random_state=0).fit(day[tr & known], y_days[tr & known])
    rows["reference: days since the trial began (no photo)"] = score(np.full(len(df), 0), rd.predict(day), y_stage,
                                                                     y_days, te, known)
    rows["constant (median days left)"] = score(np.full(len(df), np.median(y_stage[tr])),
                                                 np.full(len(df), np.median(y_days[tr & known])), y_stage, y_days, te, known)
    res["methods"] = rows
    # per storage group, best model
    ps, pdays = preds[best]
    res["stage_acc_by_storage"] = {g: float((ps == y_stage)[te & (df["storage"] == g).values].mean())
                                   for g in ("T10", "T20")}
    m = te & known
    e = np.abs(pdays - y_days)
    res["days_by_true_stage"] = {int(k): {"photos": int((m & (y_stage == k)).sum()),
                                          "true_days_left_range": [float(np.percentile(y_days[m & (y_stage == k)], 10)),
                                                                   float(np.percentile(y_days[m & (y_stage == k)], 90))],
                                          "mae": float(e[m & (y_stage == k)].mean()),
                                          "within_2": float((e[m & (y_stage == k)] <= 2).mean())}
                                 for k in (1, 2, 3, 4, 5) if (m & (y_stage == k)).any()}
    # error by true days left
    res["mae_by_true_days_left"] = {f"{lo}-{hi}": float(e[m & (y_days >= lo) & (y_days <= hi)].mean())
                                    for lo, hi in ((0, 2), (3, 5), (6, 10), (11, 20), (21, 40))
                                    if (m & (y_days >= lo) & (y_days <= hi)).any()}
    from sklearn.metrics import confusion_matrix
    one = te & (df["side"] == "a").values
    res["confusion_stage_" + best] = confusion_matrix(y_stage[one], ps[one], labels=[1, 2, 3, 4, 5]).tolist()
    json.dump(res, open(out / "avocado.json", "w"), indent=1, default=float)
    write_md(res, out / "avocado.md")
    figures(df, te, known, pdays, ps, y_days, out)
    print(open(out / "avocado.md").read())


def score(ps, pdays, y_stage, y_days, mask, known):
    one = mask  # both sides carry the same averaged prediction: count each photo
    m = mask & known
    e = np.abs(pdays[m] - y_days[m])
    # "is it still good to sell/eat tomorrow?" decision: true end > 1 day away
    return {"stage_acc": float((ps[one] == y_stage[one]).mean()),
            "stage_within_1": float((np.abs(ps[one] - y_stage[one]) <= 1).mean()),
            "days_mae": float(e.mean()), "days_within_1": float((e <= 1).mean()),
            "days_within_2": float((e <= 2).mean()),
            "photos": int(one.sum()), "photos_days": int(m.sum())}


def write_md(res, path):
    L = [f"{res['photos']} photos of {res['fruits']} avocados ({res['test_fruits']} test fruits, never seen in "
         f"training); {res['fruits_reaching_overripe']} fruits reached 'overripe' during the trial.", "",
         "| method | stage right | stage within 1 | days-left error (mean) | within 1 day | within 2 days |",
         "|---|---|---|---|---|---|"]
    for k, r in res["methods"].items():
        st = ("- | -" if "no photo" in k else f"{100 * r['stage_acc']:.1f}% | {100 * r['stage_within_1']:.1f}%")
        L.append(f"| {k} | {st} | {r['days_mae']:.2f} d | "
                 f"{100 * r['days_within_1']:.0f}% | {100 * r['days_within_2']:.0f}% |")
    L += ["", "Stage right by storage group (best model): " + ", ".join(
        f"{'10 C' if g == 'T10' else '20 C'} {100 * v:.1f}%" for g, v in res["stage_acc_by_storage"].items()),
          "", "Days-left error by the fruit's TRUE stage (10 C test fruits, best model):", "",
          "| stage | photos | true days left (10th-90th pct) | mean error | within 2 days |", "|---|---|---|---|---|"]
    for k, r in res["days_by_true_stage"].items():
        lo, hi = r["true_days_left_range"]
        L.append(f"| {k} {STAGES[int(k)]} | {r['photos']} | {lo:.0f}-{hi:.0f} | {r['mae']:.2f} d | {100 * r['within_2']:.0f}% |")
    L += ["", "Days-left error by how far away the end really is (best model): " +
          ", ".join(f"{k} days: {v:.2f}" for k, v in res["mae_by_true_days_left"].items())]
    L[0] = L[0].replace("reached 'overripe'", "(all at 10 C) reached 'overripe'")
    open(path, "w").write("\n".join(L) + "\n")


def figures(df, te, known, pdays, ps, y_days, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    m = te & known & (df["side"] == "a").values
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for g, c in (("T10", "#3b7dd8"),):
        k = m & (df["storage"] == g).values
        ax.scatter(y_days[k] + np.random.default_rng(0).uniform(-.25, .25, k.sum()), pdays[k], s=6, alpha=.4, c=c,
                   label="10 C")
    lim = max(y_days[m].max(), pdays[m].max()) + 1
    ax.plot([0, lim], [0, lim], "k--", lw=1)
    ax.set_xlabel("true days until overripe")
    ax.set_ylabel("predicted days")
    ax.set_title("Test fruits at 10 C (one photo per fruit per day)")
    fig.tight_layout()
    fig.savefig(out / "days_left_scatter.png", dpi=110)
    plt.close(fig)
    # one test fruit, day by day
    cand = df[m]
    s = cand.groupby("sample")["day"].count().idxmax()
    d = df[(df["sample"] == s) & (df["side"] == "a")].sort_values("day")
    d = d.iloc[np.linspace(0, len(d) - 1, min(8, len(d))).astype(int)]
    tiles = []
    for i, r in d.iterrows():
        img = cv2.resize(cv2.imread(r["path"]), (220, 220))
        cv2.rectangle(img, (0, 0), (220, 52), (255, 255, 255), -1)
        cv2.putText(img, f"day {r['day']}: stage {r['stage']} -> {ps[i]}", (5, 20), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 0), 1)
        cv2.putText(img, (f"left {y_days[i]:.0f} d" if y_days[i] >= 0 else "past its end") + f", said {pdays[i]:.1f}", (5, 42), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 160), 1)
        tiles.append(img)
    cv2.imwrite(str(out / "one_fruit.jpg"), np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 88])


if __name__ == "__main__":
    main()
