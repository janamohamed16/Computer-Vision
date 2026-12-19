"""Spot fake and foreign coins: flag a coin that is unlike every coin the
system was trained on, instead of forcing it into one of the known classes.

    python get_data.py --foreign                  # + Indonesian rupiah coins -> data/idr
    python fakes.py -o outputs/fakes

A counting system only knows the coins it was trained on. Shown a foreign
coin or a counterfeit, a plain classifier still answers "50 cent" with
confidence. Here every detected coin also gets a STRANGENESS score, and a
coin with a high score is set aside for a person to look at.

Scores (all on the coin crop; the same split as eurocoins.py: train groups
gp2-gp6, test groups gp1 and gp7, which are never used for training):
  confidence   1 - the highest class probability of the denomination
               classifier (ResNet-18 features + relative size, as eurocoins.py).
               The usual baseline.
  colour       how far the coin's metal colour (mean a*, b* of the inner disc
               in Lab, plus its spread) is from the training coins of the
               class it was named as (Mahalanobis distance).
  neighbours   mean cosine distance from the coin's ResNet-18 features to its
               5 nearest training coins of the class it was named as.
  combined     the larger of neighbours and colour, each divided by its 95th
               percentile on genuine coins.
Thresholds are set without the test groups: every train group is scored
against the other train groups, and the threshold flags 5% of those genuine
coins. "caught" is then measured on the test groups.

Three tests:
  foreign      real Indonesian rupiah coins (IDR 100/200/500/1000, HF
               IceKhoffi/idr-coins, MIT) mixed with the real euro test coins.
               Caveat: the rupiah photos come from another camera and
               background, which also makes them easier to separate.
  unseen euro  leave one denomination out of training, then ask whether it is
               flagged among the other test coins. Same cameras, same
               backgrounds: the hardest case for "foreign".
  counterfeits fakes made from the real euro test coins: wrong metal colour
               (a copper coin plated to look like the gold coins of the same
               photo, and the reverse; or a 20 degree hue shift),
               nickel-plated (colour removed), cast (relief softened: blur and
               lower contrast, as in cast copies), and 10% too big or too small.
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

from eurocoins import CLASSES, TEST_GROUPS, load, to_tensor

K = 5
FALSE_ALARM = 0.05


# ---------------------------------------------------------------- crops and features
def crops_of(img, boxes):
    out = []
    for x0, y0, x1, y1 in boxes.astype(int):
        out.append(cv2.resize(img[max(y0, 0):max(y1, y0 + 2), max(x0, 0):max(x1, x0 + 2)], (112, 112),
                              interpolation=cv2.INTER_AREA))
    return out


def rel_size(boxes):
    d = np.sqrt((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))
    return d / np.median(d)


_YY, _XX = np.mgrid[:112, :112]
_DISC = (_XX - 55.5) ** 2 + (_YY - 55.5) ** 2 < 40 ** 2


def colour(crops):
    """Mean and spread of a*, b* (Lab) over the inner disc of each crop."""
    f = []
    for c in crops:
        lab = cv2.cvtColor(c, cv2.COLOR_BGR2LAB).astype(np.float32)[_DISC]
        f.append(np.r_[lab[:, 1:].mean(0), lab[:, 1:].std(0), lab[:, 0].std()])
    return np.array(f)


# ---------------------------------------------------------------- counterfeits
def shift_hue(c, deg):
    hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
    hsv[..., 0] = ((hsv[..., 0].astype(int) + deg // 2) % 180).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def recolour(c, target_ab):
    """Move the metal colour to another metal's mean a*, b* (plated fake)."""
    lab = cv2.cvtColor(c, cv2.COLOR_BGR2LAB).astype(np.float32)
    ab = lab[..., 1:][_DISC].mean(0)
    lab[..., 1:] += (np.asarray(target_ab) - ab)
    return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def nickel(c):
    lab = cv2.cvtColor(c, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[..., 1:] = 128 + (lab[..., 1:] - 128) * 0.15
    return cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)


def cast(c):
    """Cast copy: fine relief lost (blur) and lower relief contrast."""
    b = cv2.GaussianBlur(c, (0, 0), 2.2).astype(np.float32)
    m = cv2.GaussianBlur(b, (0, 0), 8)
    return np.clip(m + 0.6 * (b - m), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- design CNN
def grey(crops):
    import torch
    return torch.tensor(np.stack([cv2.cvtColor(c, cv2.COLOR_BGR2GRAY) for c in crops]).astype(np.float32)[:, None] / 255)


def _prep(x):
    return ((x - 0.45) / 0.225).repeat(1, 3, 1, 1)


def _aug(x):
    import torch
    import torch.nn.functional as F
    n = len(x)
    ang = torch.rand(n) * 6.2832                          # coins lie at any angle
    c, s = torch.cos(ang), torch.sin(ang)
    sc = 1 + 0.1 * (torch.rand(n) - 0.5)
    z = torch.zeros(n)
    th = torch.stack([torch.stack([c * sc, -s * sc, z], 1), torch.stack([s * sc, c * sc, z], 1)], 1)
    x = F.grid_sample(x, F.affine_grid(th, x.shape, align_corners=False), padding_mode="border", align_corners=False)
    x = x * (0.7 + 0.6 * torch.rand(n, 1, 1, 1)) + 0.2 * (torch.rand(n, 1, 1, 1) - 0.5)
    return x.clamp(0, 1)


def train_design(crops, y, classes, epochs=12, seed=0):
    """ResNet-18 fine-tuned on GREYSCALE crops: it learns the coin's design
    (relief, numerals, stars), not its colour, so colour stays an independent check."""
    import torch
    import torchvision
    torch.manual_seed(seed)
    classes = sorted(classes)
    keep = np.isin(y, classes)
    X = grey([c for c, k in zip(crops, keep) if k])
    yt = torch.tensor(np.searchsorted(classes, y[keep]))
    net = torchvision.models.resnet18(weights="DEFAULT")
    net.fc = torch.nn.Linear(512, len(classes))
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    steps = epochs * ((len(X) + 63) // 64)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps)
    for _ in range(epochs):
        net.train()
        p = torch.randperm(len(X))
        for i in range(0, len(p), 64):
            b = p[i:i + 64]
            loss = torch.nn.functional.cross_entropy(net(_prep(_aug(X[b]))), yt[b], label_smoothing=0.1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    net.eval()
    net.classes = np.array(classes)
    return net


def run_design(net, crops):
    """Class probabilities and 512-d features (averaged over 4 rotations)."""
    import torch
    X = grey(crops)
    body = torch.nn.Sequential(*list(net.children())[:-1])
    P, F = 0, 0
    with torch.no_grad():
        for r in range(4):
            xr = _prep(torch.rot90(X, r, (2, 3)))
            f = body(xr).flatten(1)
            P = P + torch.softmax(net.fc(f), 1).numpy() / 4
            F = F + f.numpy() / 4
    return P, F


# ---------------------------------------------------------------- scoring
SCORES = ["confidence", "neighbours", "colour", "size", "combined"]


class Model:
    """Design CNN + per-class references (features, colour, relative size)."""

    def __init__(self, crops, C, R, y, photo, classes, epochs=12):
        self.net = train_design(crops, y, classes, epochs)
        keep = np.isin(y, list(classes))
        _, F = run_design(self.net, [c for c, k in zip(crops, keep) if k])
        self.Fn = F / np.linalg.norm(F, axis=1, keepdims=True)
        self.y = y[keep]
        C, R, photo = C[keep], R[keep], photo[keep]
        # colour is judged RELATIVE to the other coins of the same photo: their
        # median offset from their class colour is the photo's white balance
        mu0 = {k: C[self.y == k].mean(0) for k in self.net.classes}
        C = C - self.offsets(C, self.y, photo, mu0)
        self.col, self.size = {}, {}
        for k in self.net.classes:
            Ck = C[self.y == k]
            self.col[k] = (Ck.mean(0), np.linalg.inv(np.cov(Ck.T) + np.eye(C.shape[1]) * 1.0))
            lr = np.log(R[self.y == k])
            self.size[k] = (lr.mean(), lr.std() + 0.02)

    @staticmethod
    def offsets(C, labels, photo, mu):
        """Per coin: median over the OTHER coins of its photo of (colour - class colour).
        Only the a*, b* means are shifted; with no other coin the offset is 0."""
        off = np.zeros_like(C)
        d = C[:, :2] - np.array([mu[k][:2] for k in labels])
        for p in np.unique(photo):
            idx = np.where(photo == p)[0]
            for i in idx:
                o = idx[idx != i]
                if len(o):
                    off[i, :2] = np.median(d[o], 0)
        return off

    def photo_offsets(self, crops, C, photo):
        """Offsets for a set of (genuine) photos, from the design CNN's class names."""
        P, _ = run_design(self.net, crops)
        pred = self.net.classes[P.argmax(1)]
        return self.offsets(C, pred, photo, {k: v[0] for k, v in self.col.items()})

    def scores(self, crops, C, R, offset=None):
        P, F = run_design(self.net, crops)
        if offset is not None:
            C = C - offset
        pred = self.net.classes[P.argmax(1)]
        Fn = F / np.linalg.norm(F, axis=1, keepdims=True)
        sim = Fn @ self.Fn.T
        s = {q: np.empty(len(crops)) for q in SCORES[:-1]}
        s["confidence"] = 1 - P.max(1)
        for i, k in enumerate(pred):
            s["neighbours"][i] = 1 - np.sort(sim[i, self.y == k])[::-1][:K].mean()
            mu, icov = self.col[k]
            d = C[i] - mu
            s["colour"][i] = np.sqrt(d @ icov @ d)
            m, sd = self.size[k]
            s["size"][i] = abs(np.log(R[i]) - m) / sd
        return s, pred


def combine(s, ref):
    """Flag when EITHER the design or the colour is out of line."""
    return np.maximum(s["neighbours"] / ref["neighbours"], s["colour"] / ref["colour"])


def with_combined(s, p95):
    s = dict(s)
    s["combined"] = combine(s, p95)
    return s


def genuine_reference(tr):
    """Each train group scored by a model trained on the other train groups."""
    allk = set(range(len(CLASSES)))
    out = {q: [] for q in SCORES[:-1]}
    for g in np.unique(tr["g"]):
        m = tr["g"] == g
        idx, jdx = np.where(~m)[0], np.where(m)[0]
        mdl = Model([tr["crops"][i] for i in idx], tr["C"][idx], tr["R"][idx], tr["y"][idx], tr["p"][idx], allk)
        cj = [tr["crops"][i] for i in jdx]
        s, _ = mdl.scores(cj, tr["C"][jdx], tr["R"][jdx], mdl.photo_offsets(cj, tr["C"][jdx], tr["p"][jdx]))
        for q in out:
            out[q].append(s[q])
        print("calibration fold", g, flush=True)
    out = {q: np.concatenate(v) for q, v in out.items()}
    p95 = {q: float(np.percentile(v, 95)) for q, v in out.items()}
    out["combined"] = combine(out, p95)
    thr = {q: float(np.percentile(v, 100 * (1 - FALSE_ALARM))) for q, v in out.items()}
    return thr, p95


def evaluate(known, odd, thr):
    from sklearn.metrics import roc_auc_score
    r = {}
    for q in thr:
        a, b = known[q], odd[q]
        r[q] = {"auroc": float(roc_auc_score(np.r_[np.zeros(len(a)), np.ones(len(b))], np.r_[a, b])),
                "caught": float((b > thr[q]).mean()), "genuine_flagged": float((a > thr[q]).mean())}
    return r


# ---------------------------------------------------------------- main
def euro_table(items):
    D, C, R, y, g, crops, p = [], [], [], [], [], [], []
    for n, it in enumerate(items):
        cr = crops_of(it["img"], it["boxes"])
        crops += cr
        C.append(colour(cr))
        R.append(rel_size(it["boxes"]))
        y.append(it["labels"])
        g += [it["group"]] * len(cr)
        p += [n] * len(cr)
    return {"p": np.array(p), "C": np.concatenate(C), "R": np.concatenate(R), "y": np.concatenate(y),
            "g": np.array(g), "crops": crops}


def idr_crops(root, max_n=None):
    j = json.load(open(root / "_annotations.coco.json"))
    names = {c["id"]: c["name"] for c in j["categories"]}
    imgs = {i["id"]: i for i in j["images"]}
    crops, labels = [], []
    for a in j["annotations"][:max_n]:
        img = cv2.imread(str(root / imgs[a["image_id"]]["file_name"]))
        if img is None:
            continue
        x, y, w, h = [int(v) for v in a["bbox"]]
        c = img[y:y + h, x:x + w]
        # bring the coin to the pixel size of the euro coins (about 100 px) first
        c = cv2.resize(c, (100, 100), interpolation=cv2.INTER_AREA)
        crops.append(cv2.resize(c, (112, 112), interpolation=cv2.INTER_LINEAR))
        labels.append(names[a["category_id"]])
    return crops, labels


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-o", "--out", default=str(HERE / "outputs" / "fakes"))
    ap.add_argument("--idr", default=str(HERE / "data" / "idr"))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    import torch
    torch.set_num_threads(4)
    rng = np.random.default_rng(0)

    items = load()
    tr = euro_table([i for i in items if i["group"] not in TEST_GROUPS])
    te = euro_table([i for i in items if i["group"] in TEST_GROUPS])
    allk = set(range(len(CLASSES)))
    res = {"train_coins": int(len(tr["y"])), "test_coins": int(len(te["y"])), "false_alarm_target": FALSE_ALARM}

    thr, p95 = genuine_reference(tr)
    full = Model(tr["crops"], tr["C"], tr["R"], tr["y"], tr["p"], allk)
    off_te = full.photo_offsets(te["crops"], te["C"], te["p"])
    s_gen, pred_gen = full.scores(te["crops"], te["C"], te["R"], off_te)
    s_gen = with_combined(s_gen, p95)
    res["thresholds"] = thr
    res["denomination_accuracy_design_cnn"] = float((pred_gen == te["y"]).mean())
    res["genuine_test_flagged"] = {q: float((s_gen[q] > thr[q]).mean()) for q in thr}
    print("design CNN denomination accuracy", res["denomination_accuracy_design_cnn"], flush=True)

    # ---- foreign: Indonesian rupiah
    idr = Path(a.idr)
    foreign_examples = []
    if (idr / "_annotations.coco.json").exists():
        crops, lab = idr_crops(idr)
        C = colour(crops)
        R = np.ones(len(crops))          # one coin per photo: no relative size, so take the median
        s, pred = full.scores(crops, C, R)
        s = with_combined(s, p95)
        s.pop("size")
        res["foreign_rupiah"] = {"coins": len(crops), **evaluate(s_gen, s, {q: thr[q] for q in s}),
                                 "named_as": {CLASSES[k]: int((pred == k).sum()) for k in np.unique(pred)}}
        res["foreign_rupiah"]["caught_by_coin_combined"] = {
            n: float((s["combined"][np.array(lab) == n] > thr["combined"]).mean()) for n in sorted(set(lab))}
        o = np.argsort(-s["combined"])
        foreign_examples = [crops[i] for i in o[:4]] + [crops[i] for i in o[-4:]]
    else:
        print("no rupiah data: run get_data.py --foreign")

    # ---- unseen euro denomination (leave one out)
    loo = {}
    for k in range(len(CLASSES)):
        mdl = Model(tr["crops"], tr["C"], tr["R"], tr["y"], tr["p"], allk - {k})
        s, _ = mdl.scores(te["crops"], te["C"], te["R"], mdl.photo_offsets(te["crops"], te["C"], te["p"]))
        m = te["y"] == k
        # no calibration folds here: the threshold flags 5% of the known TEST coins
        p95k = {q: float(np.percentile(v[~m], 95)) for q, v in s.items()}
        s = with_combined(s, p95k)
        thk = {q: float(np.percentile(v[~m], 95)) for q, v in s.items()}
        r = evaluate({q: v[~m] for q, v in s.items()}, {q: v[m] for q, v in s.items()}, thk)
        r["coins"] = int(m.sum())
        loo[CLASSES[k]] = r
        print("unseen", CLASSES[k], {q: round(v["auroc"], 2) for q, v in r.items() if isinstance(v, dict)}, flush=True)
    res["unseen_euro"] = loo
    res["unseen_euro_mean"] = {q: {mm: float(np.mean([loo[c][q][mm] for c in loo])) for mm in ("auroc", "caught")}
                               for q in SCORES}

    # ---- counterfeits made from the real test coins
    fam_ab = {}
    fams = {"copper": ("1_cent", "2_cent", "5_cent"), "gold": ("10_cent", "20_cent", "50_cent")}
    for fam, ks in fams.items():
        sel = np.isin(tr["y"], [CLASSES.index(c) for c in ks])
        fam_ab[fam] = np.mean([full.col[CLASSES.index(c)][0][:2] for c in ks], 0)   # white-balance corrected
    copper = np.isin(te["y"], [CLASSES.index(c) for c in fams["copper"]])
    gold = np.isin(te["y"], [CLASSES.index(c) for c in fams["gold"]])

    def fake_set(name, fn, mask=None, size=1.0):
        idx = np.where(mask)[0] if mask is not None else np.arange(len(te["y"]))
        cr = [fn(te["crops"][i], off_te[i, :2]) for i in idx]
        # one fake among genuine coins: the photo's white balance comes from the genuine others
        s, _ = full.scores(cr, colour(cr), te["R"][idx] * size, off_te[idx])
        r = evaluate(s_gen, with_combined(s, p95), thr)
        r["coins"] = int(len(idx))
        print("fake", name, {q: round(v["caught"], 2) for q, v in r.items() if isinstance(v, dict)}, flush=True)
        return r, cr

    fakes, ex = {}, {}
    fakes["copper coin plated gold"], ex["plated gold"] = fake_set("copper->gold", lambda c, o: recolour(c, fam_ab["gold"] + o), copper)
    fakes["gold coin plated copper"], ex["plated copper"] = fake_set("gold->copper", lambda c, o: recolour(c, fam_ab["copper"] + o), gold)
    fakes["nickel-plated (no colour)"], ex["nickel"] = fake_set("nickel", lambda c, o: nickel(c))
    fakes["hue shifted 20 degrees"], _ = fake_set("hue20", lambda c, o: shift_hue(c, 20))
    fakes["cast copy (soft relief)"], ex["cast"] = fake_set("cast", lambda c, o: cast(c))
    fakes["10% too big"], _ = fake_set("big", lambda c, o: c, None, 1.10)
    fakes["10% too small"], _ = fake_set("small", lambda c, o: c, None, 0.90)
    res["counterfeits"] = fakes

    json.dump(res, open(out / "fakes.json", "w"), indent=1)
    write_md(res, out / "fakes.md")
    figure(te["crops"], ex, foreign_examples, out / "fakes_examples.jpg", rng)
    print(open(out / "fakes.md").read())


def write_md(res, path):
    Q = SCORES
    L = [f"Design CNN (greyscale) names the denomination of {100 * res['denomination_accuracy_design_cnn']:.1f}% "
         "of the genuine test coins.", "",
         f"Genuine euro test coins: {res['test_coins']}. Thresholds flag 5% of genuine train-group coins "
         f"(on the test groups they flag: " +
         ", ".join(f"{q} {100 * res['genuine_test_flagged'][q]:.1f}%" for q in Q) + ").", "",
         "| test | coins | " + " | ".join(f"{q}: caught (AUROC)" for q in Q) + " |",
         "|---|---|" + "---|" * len(Q)]

    def row(name, r):
        return f"| {name} | {r['coins']} | " + " | ".join(
            f"{100 * r[q]['caught']:.0f}% ({r[q]['auroc']:.2f})" if q in r else "-" for q in Q) + " |"
    if "foreign_rupiah" in res:
        L.append(row("foreign: Indonesian rupiah", res["foreign_rupiah"]))
    m = res["unseen_euro_mean"]
    L.append("| unseen euro denomination (mean of 8; threshold from the known test coins) | 220 | " + " | ".join(
        f"{100 * m[q]['caught']:.0f}% ({m[q]['auroc']:.2f})" for q in Q) + " |")
    for k, r in res["counterfeits"].items():
        L.append(row("fake: " + k, r))
    L += ["", "Unseen euro denomination, one at a time (combined score):", "",
          "| left out | coins | caught | AUROC |", "|---|---|---|---|"]
    for k, r in res["unseen_euro"].items():
        L.append(f"| {k} | {r['coins']} | {100 * r['combined']['caught']:.0f}% | {r['combined']['auroc']:.2f} |")
    if "foreign_rupiah" in res:
        L += ["", "Rupiah coins caught (combined): " + ", ".join(
            f"{k} {100 * v:.0f}%" for k, v in res["foreign_rupiah"]["caught_by_coin_combined"].items()),
              "Named as (if not flagged): " + ", ".join(f"{k} {v}" for k, v in res["foreign_rupiah"]["named_as"].items())]
    open(path, "w").write("\n".join(L) + "\n")


def figure(crops, ex, foreign, path, rng):
    rows = []
    idx = rng.choice(len(crops), 8, replace=False)
    rows.append([crops[i] for i in idx])
    for k in ("plated gold", "plated copper", "nickel", "cast"):
        if k in ex and len(ex[k]):
            j = rng.choice(len(ex[k]), min(8, len(ex[k])), replace=False)
            r = [ex[k][i] for i in j]
            rows.append(r + [np.full_like(crops[0], 255)] * (8 - len(r)))
    if foreign:
        rows.append(foreign)
    grid = np.vstack([np.hstack(r) for r in rows])
    cv2.imwrite(str(path), grid, [cv2.IMWRITE_JPEG_QUALITY, 90])


if __name__ == "__main__":
    main()
