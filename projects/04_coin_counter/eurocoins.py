"""Count coins and add up their value in real photos (Eurocoin Vision Dataset).

    python get_data.py                                   # 96 photos, 911 labelled coins -> data/eurocoin
    python eurocoins.py train -o runs/frcnn              # fine-tune the detector on the TRAIN photo groups
    python eurocoins.py eval --model runs/frcnn/model.pt -o outputs/euro

No Egyptian-coin dataset with labelled photos is public, so the method is
evaluated on euro coins, which raise the same problems: 8 denominations in
3 metal families (copper 1/2/5 c, "Nordic gold" 10/20/50 c, bimetal 1/2 EUR)
where coins of one family differ mainly in SIZE.

The photos come in 7 groups (gp1, gp2, ...), each shot by one person with one
phone on one background. Test = 2 whole groups (gp1, gp7: 26 photos, 220
coins); nothing from those groups is used for training or tuning. There is
no reference object in the photos, so absolute size (mm) is unknown; size is
used RELATIVE to the other coins in the same photo.

Methods:
  hough        HoughCircles (gradient-ALT), radius range relative to the image
               size, threshold tuned on the train groups. Counts only.
  frcnn        Faster R-CNN (MobileNet-V3 FPN, COCO-pretrained) fine-tuned on
               the train groups to detect and name the 8 denominations.
  frcnn+size   the same boxes, re-labelled by a classifier on (CNN appearance
               features of the crop, coin diameter / median diameter in the
               photo); family from appearance, denomination from relative size.

Measures per test photo: detection precision / recall (IoU >= 0.5), count
error, value error (EUR) and how often the total is exactly right.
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

CLASSES = ["10_cent", "1_cent", "1_euro", "20_cent", "2_cent", "2_euro", "50_cent", "5_cent"]
VALUE = {"1_cent": 0.01, "2_cent": 0.02, "5_cent": 0.05, "10_cent": 0.10, "20_cent": 0.20, "50_cent": 0.50,
         "1_euro": 1.0, "2_euro": 2.0}
FAMILY = {"1_cent": "copper", "2_cent": "copper", "5_cent": "copper", "10_cent": "gold", "20_cent": "gold",
          "50_cent": "gold", "1_euro": "bimetal", "2_euro": "bimetal"}
ORDER = ["1_cent", "2_cent", "5_cent", "10_cent", "20_cent", "50_cent", "1_euro", "2_euro"]
TEST_GROUPS = ("gp1", "gp7")
MAX_SIDE = 1024
DATA = HERE / "data" / "eurocoin"


# ---------------------------------------------------------------- data
def load(data=DATA):
    """All photos resized to MAX_SIDE, boxes as x0, y0, x1, y1 in that frame."""
    from PIL import Image, ImageOps
    items = []
    for line in open(data / "data" / "train" / "metadata.jsonl"):
        r = json.loads(line)
        # The labels were drawn on the photo as displayed (EXIF rotation applied)
        # but stored as if the stored width/height applied, so for rotated phone
        # photos (gp1, gp4) x and y are stretched by stored/displayed size.
        # Undo that: show the photo upright and rescale the boxes.
        pil = Image.open(data / "data" / "train" / r["file_name"])
        raw_w, raw_h = pil.size
        pil = ImageOps.exif_transpose(pil).convert("RGB")
        disp_w, disp_h = pil.size
        img = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
        s = MAX_SIDE / max(img.shape[:2])
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        b = np.array(r["objects"]["bbox"], np.float64).reshape(-1, 4)
        b *= [disp_w / raw_w, disp_h / raw_h, disp_w / raw_w, disp_h / raw_h]
        b *= s
        b[:, 2:] += b[:, :2]
        items.append({"name": r["file_name"], "group": r["file_name"].split("__")[0], "img": img, "boxes": b,
                      "labels": np.array(r["objects"]["category"], np.int64)})
    return items


def iou(a, b):
    x0, y0 = np.maximum(a[:, None, 0], b[None, :, 0]), np.maximum(a[:, None, 1], b[None, :, 1])
    x1, y1 = np.minimum(a[:, None, 2], b[None, :, 2]), np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    area = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])
    return inter / (area(a)[:, None] + area(b)[None] - inter + 1e-9)


def match(pred, gt, thr=0.5):
    """Greedy one-to-one matching by IoU. Returns list of (pred_idx, gt_idx)."""
    if len(pred) == 0 or len(gt) == 0:
        return []
    M = iou(pred, gt)
    pairs = []
    while True:
        i, j = np.unravel_index(np.argmax(M), M.shape)
        if M[i, j] < thr:
            break
        pairs.append((int(i), int(j)))
        M[i, :] = -1
        M[:, j] = -1
    return pairs


# ---------------------------------------------------------------- hough
def hough(img, param2=0.85, rmin_frac=0.02, rmax_frac=0.2):
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 1.5)
    m = min(img.shape[:2])
    c = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT_ALT, dp=1.5, minDist=int(m * rmin_frac * 2), param1=150,
                         param2=param2, minRadius=int(m * rmin_frac), maxRadius=int(m * rmax_frac))
    if c is None:
        return np.zeros((0, 4))
    c = c.reshape(-1, 3)
    return np.c_[c[:, 0] - c[:, 2], c[:, 1] - c[:, 2], c[:, 0] + c[:, 2], c[:, 1] + c[:, 2]]


def tune_hough(items):
    best = None
    for p2 in (0.7, 0.75, 0.8, 0.85, 0.9):
        for rmin in (0.015, 0.025, 0.04):
            f1 = []
            for it in items:
                b = hough(it["img"], p2, rmin)
                tp = len(match(b, it["boxes"], 0.3))
                f1.append(2 * tp / max(len(b) + len(it["boxes"]), 1))
            s = float(np.mean(f1))
            if best is None or s > best[0]:
                best = (s, p2, rmin)
    return {"param2": best[1], "rmin_frac": best[2], "train_f1_iou0.3": best[0]}


# ---------------------------------------------------------------- faster r-cnn
def build_frcnn(num_classes=len(CLASSES) + 1, pretrained=True):
    import torchvision
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    m = torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn(
        weights="DEFAULT" if pretrained else None, min_size=640, max_size=MAX_SIDE,
        box_detections_per_img=100)
    m.roi_heads.box_predictor = FastRCNNPredictor(m.roi_heads.box_predictor.cls_score.in_features, num_classes)
    return m


def to_tensor(img):
    import torch
    return torch.from_numpy(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float() / 255


def augment(img, boxes, rng):
    """Flips, 90-degree turns and colour jitter (coins look the same any way up)."""
    h, w = img.shape[:2]
    b = boxes.copy()
    if rng.random() < 0.5:
        img = img[:, ::-1]
        b[:, [0, 2]] = w - b[:, [2, 0]]
    if rng.random() < 0.5:
        img = img[::-1]
        b[:, [1, 3]] = h - b[:, [3, 1]]
    if rng.random() < 0.5:                              # transpose = 90 deg turn + flip
        img = img.transpose(1, 0, 2)
        b = b[:, [1, 0, 3, 2]]
    img = np.clip(img.astype(np.float32) * rng.uniform(0.75, 1.25) + rng.uniform(-20, 20), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(img), b


def cmd_train(a):
    import torch
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    items = [i for i in load() if i["group"] not in TEST_GROUPS]
    model = build_frcnn()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=0.01, momentum=0.9, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, [int(a.epochs * 0.7)], 0.1)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = []
    for ep in range(a.epochs):
        model.train()
        t0, tot = time.time(), 0.0
        for k in rng.permutation(len(items)):
            it = items[k]
            img, b = augment(it["img"], it["boxes"], rng)
            tgt = {"boxes": torch.tensor(b, dtype=torch.float32), "labels": torch.tensor(it["labels"] + 1)}
            loss = sum(model([to_tensor(img)], [tgt]).values())
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss)
        sched.step()
        log.append({"epoch": ep + 1, "loss": tot / len(items), "sec": time.time() - t0})
        print(f"epoch {ep + 1}: loss {tot / len(items):.3f} ({time.time() - t0:.0f}s)", flush=True)
    torch.save({k: v.half() for k, v in model.state_dict().items()}, out / "model.pt")
    json.dump(log, open(out / "train_log.json", "w"), indent=1)


def frcnn_predict(model, img, score=0.5):
    import torch
    with torch.no_grad():
        o = model([to_tensor(img)])[0]
    keep = o["scores"].numpy() >= score
    return o["boxes"].numpy()[keep], o["labels"].numpy()[keep] - 1, o["scores"].numpy()[keep]


def load_frcnn(path):
    import torch
    m = build_frcnn(pretrained=False)
    m.load_state_dict({k: v.float() for k, v in torch.load(path, map_location="cpu").items()})
    return m.eval()


# ---------------------------------------------------------------- size-aware relabelling
def crop_features(items_boxes):
    """ResNet-18 (ImageNet) features of each coin crop + relative diameter."""
    import torch
    import torchvision
    net = torchvision.models.resnet18(weights="DEFAULT")
    net.fc = torch.nn.Identity()
    net.eval()
    mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    feats = []
    for img, boxes in items_boxes:
        if len(boxes) == 0:
            feats.append(np.zeros((0, 514)))
            continue
        crops = []
        for x0, y0, x1, y1 in boxes.astype(int):
            c = img[max(y0, 0):max(y1, y0 + 2), max(x0, 0):max(x1, x0 + 2)]
            crops.append((to_tensor(cv2.resize(c, (112, 112))) - mean) / std)
        with torch.no_grad():
            f = net(torch.stack(crops)).numpy()
        d = np.sqrt((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))   # handles tilted (elliptic) coins
        rel = d / np.median(d)
        feats.append(np.c_[f, 4 * np.log(rel), 4 * rel])
    return feats


def fit_relabeller(items):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    F = crop_features([(i["img"], i["boxes"]) for i in items])
    X = np.concatenate(F)
    y = np.concatenate([i["labels"] for i in items])
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.5)).fit(X, y)


# ---------------------------------------------------------------- evaluation
def score_photo(pred_boxes, pred_labels, it):
    pairs = match(pred_boxes, it["boxes"])
    v_true = sum(VALUE[CLASSES[l]] for l in it["labels"])
    r = {"photo": it["name"], "n_true": int(len(it["boxes"])), "n_pred": int(len(pred_boxes)), "tp": len(pairs),
         "value_true": round(v_true, 2)}
    if pred_labels is not None:
        r["value_pred"] = round(sum(VALUE[CLASSES[l]] for l in pred_labels), 2)
        r["label_correct"] = int(sum(pred_labels[i] == it["labels"][j] for i, j in pairs))
    return r


def summarise(rows):
    n_true = sum(r["n_true"] for r in rows)
    n_pred = sum(r["n_pred"] for r in rows)
    tp = sum(r["tp"] for r in rows)
    s = {"photos": len(rows), "coins": n_true, "precision": tp / max(n_pred, 1), "recall": tp / max(n_true, 1),
         "count_mae": float(np.mean([abs(r["n_pred"] - r["n_true"]) for r in rows])),
         "count_exact": float(np.mean([r["n_pred"] == r["n_true"] for r in rows]))}
    if "value_pred" in rows[0]:
        s["denomination_acc_on_matched"] = sum(r["label_correct"] for r in rows) / max(tp, 1)
        s["value_mae_eur"] = float(np.mean([abs(r["value_pred"] - r["value_true"]) for r in rows]))
        s["value_exact"] = float(np.mean([abs(r["value_pred"] - r["value_true"]) < 0.005 for r in rows]))
    return s


def draw(img, boxes, labels, gt=None):
    o = img.copy()
    if gt is not None:
        for x0, y0, x1, y1 in gt.astype(int):
            cv2.rectangle(o, (x0, y0), (x1, y1), (0, 200, 0), 2)
    for k, (x0, y0, x1, y1) in enumerate(boxes.astype(int)):
        cv2.rectangle(o, (x0, y0), (x1, y1), (0, 0, 255), 2)
        if labels is not None:
            t = CLASSES[labels[k]].replace("_cent", "c").replace("_euro", "E")
            cv2.putText(o, t, (x0 + 3, y0 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 3)
            cv2.putText(o, t, (x0 + 3, y0 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 200), 2)
    return o


def cmd_eval(a):
    from sklearn.metrics import confusion_matrix
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    items = load()
    train = [i for i in items if i["group"] not in TEST_GROUPS]
    test = [i for i in items if i["group"] in TEST_GROUPS]
    res = {"train": {"photos": len(train), "coins": int(sum(len(i["boxes"]) for i in train))},
           "test_groups": list(TEST_GROUPS)}
    # hough
    hp = tune_hough(train)
    res["hough_params"] = hp
    rows_h = [score_photo(hough(it["img"], hp["param2"], hp["rmin_frac"]), None, it) for it in test]
    res["hough"] = summarise(rows_h)
    # relabeller, also scored with perfect boxes (= denomination accuracy alone)
    rel = fit_relabeller(train)
    Fg = crop_features([(i["img"], i["boxes"]) for i in test])
    yg = np.concatenate([i["labels"] for i in test])
    pg = rel.predict(np.concatenate(Fg))
    fam = lambda a: np.array([FAMILY[CLASSES[i]] for i in a])
    res["relabeller_on_true_boxes"] = {"accuracy": float((pg == yg).mean()),
                                       "metal_family_accuracy": float((fam(pg) == fam(yg)).mean()),
                                       "within_family_accuracy": float((pg == yg)[fam(pg) == fam(yg)].mean())}
    # appearance only (no relative size) for comparison
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    Ftr = np.concatenate(crop_features([(i["img"], i["boxes"]) for i in train]))
    ytr = np.concatenate([i["labels"] for i in train])
    app = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.5)).fit(Ftr[:, :-2], ytr)
    res["appearance_only_on_true_boxes"] = {"accuracy": float((app.predict(np.concatenate(Fg)[:, :-2]) == yg).mean())}
    cm_true = confusion_matrix(yg, pg, labels=[CLASSES.index(c) for c in ORDER])
    # faster r-cnn
    per = {"hough": rows_h}
    if a.model and Path(a.model).exists():
        model = load_frcnn(a.model)
        rows_f, rows_fs, preds = [], [], []
        for it in test:
            b, l, s = frcnn_predict(model, it["img"], a.score)
            rows_f.append(score_photo(b, l, it))
            l2 = rel.predict(crop_features([(it["img"], b)])[0]) if len(b) else l
            rows_fs.append(score_photo(b, l2, it))
            preds.append((b, l, l2))
        res["frcnn"] = summarise(rows_f)
        res["frcnn+size"] = summarise(rows_fs)
        per.update({"frcnn": rows_f, "frcnn+size": rows_fs})
        # figures: 3 test photos
        for k, idx in enumerate([0, len(test) // 2, len(test) - 1]):
            it = test[idx]
            b, l, l2 = preds[idx]
            hb = hough(it["img"], hp["param2"], hp["rmin_frac"])
            top = np.hstack([draw(it["img"], hb, None, it["boxes"]), draw(it["img"], b, l2, it["boxes"])])
            s = 1100 / top.shape[1]
            cv2.imwrite(str(out / f"example_{k}.jpg"), cv2.resize(top, None, fx=s, fy=s), [cv2.IMWRITE_JPEG_QUALITY, 85])
    json.dump(res, open(out / "results.json", "w"), indent=1)
    json.dump(per, open(out / "per_photo.json", "w"), indent=1)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    cmn = cm_true / cm_true.sum(1, keepdims=True).clip(min=1)
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(ORDER)):
        for j in range(len(ORDER)):
            if cm_true[i, j]:
                ax.text(j, i, cm_true[i, j], ha="center", va="center", fontsize=8,
                        color="white" if cmn[i, j] > 0.5 else "black")
    ax.set_xticks(range(len(ORDER)), ORDER, rotation=45, fontsize=8)
    ax.set_yticks(range(len(ORDER)), ORDER, fontsize=8)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title("denomination from appearance + relative size\n(test photos, labelled boxes)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "confusion_denomination.png", dpi=130)
    plt.close(fig)

    def line(n, s):
        v = (f"{s['denomination_acc_on_matched']:.1%} | {s['value_mae_eur']:.2f} | {s['value_exact']:.0%}"
             if "value_mae_eur" in s else "- | - | -")
        return (f"| {n} | {s['precision']:.1%} | {s['recall']:.1%} | {s['count_mae']:.2f} | {s['count_exact']:.0%} | {v} |")
    md = [f"Test: {res['hough']['photos']} photos, {res['hough']['coins']} coins from groups "
          f"{', '.join(TEST_GROUPS)} (never seen in training).", "",
          "| method | precision | recall | count error / photo | count exact | denomination correct | value error (EUR) / photo | total exact |",
          "|---|---|---|---|---|---|---|---|", line("Hough circles", res["hough"])]
    for k in ("frcnn", "frcnn+size"):
        if k in res:
            md.append(line({"frcnn": "Faster R-CNN", "frcnn+size": "Faster R-CNN + size-aware relabel"}[k], res[k]))
    md += ["", f"Denomination from the labelled boxes (no detection errors): appearance only "
           f"{res['appearance_only_on_true_boxes']['accuracy']:.1%}, appearance + relative size "
           f"{res['relabeller_on_true_boxes']['accuracy']:.1%}; metal family (copper / gold / bimetal) right "
           f"{res['relabeller_on_true_boxes']['metal_family_accuracy']:.1%}, denomination right when the family is right "
           f"{res['relabeller_on_true_boxes']['within_family_accuracy']:.1%}."]
    (out / "results.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["train", "eval"])
    ap.add_argument("-o", "--out", default=str(HERE / "outputs" / "euro"))
    ap.add_argument("--model", default=str(HERE / "outputs" / "euro" / "frcnn.pt"))
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--score", type=float, default=0.5)
    a = ap.parse_args(argv)
    {"train": cmd_train, "eval": cmd_eval}[a.cmd](a)


if __name__ == "__main__":
    main()
