"""Full evaluation for the report: lab test set, real field photos, field
adaptation, Grad-CAM and error analysis.

    python evaluate.py --knn runs/knn --cnn runs/cnn -o outputs

Needs data/split.csv and data/field_split.csv from get_data.py.
Writes into ``-o``:
    results.md                 the tables used in the README
    results.json               every number
    confusion_*.png            confusion matrices
    gradcam_lab.jpg            Grad-CAM, one test leaf per class
    gradcam_field.jpg          Grad-CAM on field photos (right and wrong)
    errors_lab.jpg             the CNN's mistakes on the lab test set
    (runs/field_adapted/model.pt: the CNN after adapting its head to field photos)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # this folder, for cvcommon/

import cv2
import numpy as np
import torch

import classical
from cvcommon import dl, transfer

HERE = Path(__file__).resolve().parent


def short(c: str) -> str:
    return {"Spider_mites Two-spotted_spider_mite": "Spider_mites",
            "Tomato_Yellow_Leaf_Curl_Virus": "Yellow_Leaf_Curl", "Tomato_mosaic_virus": "Mosaic_virus",
            "Septoria_leaf_spot": "Septoria"}.get(c, c)


def tile(images, labels, cols=5, size=200, title_h=34):
    rows = []
    for i in range(0, len(images), cols):
        row = []
        for im, lab in zip(images[i:i + cols], labels[i:i + cols]):
            im = cv2.resize(im, (size, size))
            pad = np.full((title_h, size, 3), 255, np.uint8)
            for k, line in enumerate(lab.split("\n")[:2]):
                cv2.putText(pad, line[:30], (4, 14 + 16 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
            row.append(np.vstack([pad, im]))
        while len(row) < cols:
            row.append(np.full_like(row[0], 255))
        rows.append(np.hstack(row))
    return np.vstack(rows)


def cam_image(model, meta, path, target=None):
    bgr = cv2.imread(path)
    x = dl.bgr_to_tensor(bgr, meta["img_size"])
    with torch.no_grad():
        prob = torch.softmax(model(x), 1)[0].numpy()
    pred = int(prob.argmax())
    cam = dl.grad_cam(model, x, pred if target is None else target)
    vis = dl.overlay_heatmap(cv2.resize(bgr, (meta["img_size"],) * 2), cam)
    return vis, pred, float(prob[pred])


def metrics_table(rows):
    md = ["| model | test set | accuracy | balanced acc. | macro-F1 |", "|---|---|---|---|---|"]
    for name, ds, r in rows:
        md.append(f"| {name} | {ds} | {r['accuracy']:.3f} | {r['balanced_accuracy']:.3f} | {r['macro_f1']:.3f} |")
    return "\n".join(md)


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(HERE / "data"))
    ap.add_argument("--knn", default="runs/knn")
    ap.add_argument("--cnn", default="runs/cnn")
    ap.add_argument("-o", "--out", default=str(HERE / "outputs"))
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    data = Path(a.data)
    res: dict = {}

    rows = transfer.read_split(data / "split.csv")
    field = transfer.read_split(data / "field_split.csv")
    classes = sorted({r["label"] for r in rows})
    field_classes = sorted({r["label"] for r in field})
    knn_rep = json.load(open(Path(a.knn) / "report.json"))
    cnn_rep = json.load(open(Path(a.cnn) / "report.json"))
    res["lab_test"] = {"knn": knn_rep, "cnn": cnn_rep}

    # ---- field photos (PlantDoc), never seen in training
    import joblib
    knn = joblib.load(Path(a.knn) / "knn.joblib")["model"]
    model, meta = dl.load_checkpoint(Path(a.cnn) / "model.pt")
    ftest = [r for r in field if r["split"] == "field_test"]
    y_f = np.array([classes.index(r["label"]) for r in ftest])
    Xk = classical.extract([r["path"] for r in ftest])
    pk = knn.predict_proba(Xk)
    ftest_loader = torch.utils.data.DataLoader(
        transfer.CsvImages(ftest, classes, dl.transforms(meta["img_size"], False)), batch_size=32, num_workers=2)
    _, pc = dl.predict_proba(model, ftest_loader)
    present = sorted(set(y_f.tolist()))
    knn_f = dl.classification_report(y_f, pk, classes)
    cnn_f = dl.classification_report(y_f, pc, classes)
    for r in (knn_f, cnn_f):   # macro over the classes that occur in the field set
        r["macro_f1"] = float(np.mean([r["per_class"][classes[i]]["f1"] for i in present]))
    res["field_test"] = {"knn": knn_f, "cnn": cnn_f}

    # ---- field adaptation: retrain only the head on lab + field-train features
    tr_lab = [r for r in rows if r["split"] == "train"]
    ftrain = [r for r in field if r["split"] == "field_train"]
    ev = dl.transforms(meta["img_size"], False)
    aug = dl.transforms(meta["img_size"], True)
    mk = lambda rs, tf: torch.utils.data.DataLoader(transfer.CsvImages(rs, classes, tf), batch_size=32, num_workers=3)
    rng = np.random.default_rng(0)
    lab_sub = [tr_lab[i] for i in rng.permutation(len(tr_lab))[:3000]]
    X1, y1 = transfer.extract_features(model, mk(lab_sub, ev), log=lambda s: None)
    # field photos are few: 3 augmented passes each
    Xf, yf = zip(*[transfer.extract_features(model, mk(ftrain, aug), log=lambda s: None) for _ in range(3)])
    Xv, yv = transfer.extract_features(model, mk(ftest, ev), log=lambda s: None)
    Xtr = torch.cat([X1, *Xf]); ytr = torch.cat([y1, *yf])
    w = torch.ones(len(ytr)); w[len(y1):] = 3.0
    head = torch.nn.Linear(Xtr.shape[1], len(classes))
    head.load_state_dict(model.fc.state_dict())
    # held-out field_test is NOT used for model selection: fixed 40 epochs
    opt = torch.optim.AdamW(head.parameters(), 5e-4, weight_decay=1e-4)
    lf = torch.nn.CrossEntropyLoss(reduction="none")
    g = torch.Generator().manual_seed(0)
    for ep in range(40):
        perm = torch.randperm(len(ytr), generator=g)
        for i in range(0, len(perm), 256):
            b = perm[i:i + 256]
            loss = (lf(head(Xtr[b]), ytr[b]) * w[b]).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    model.fc.load_state_dict(head.state_dict())
    _, pa = dl.predict_proba(model, ftest_loader)
    ad_f = dl.classification_report(y_f, pa, classes)
    ad_f["macro_f1"] = float(np.mean([ad_f["per_class"][classes[i]]["f1"] for i in present]))
    _, pa_lab = dl.predict_proba(model, mk([r for r in rows if r["split"] == "test"], ev))
    y_lab = np.array([classes.index(r["label"]) for r in rows if r["split"] == "test"])
    ad_lab = dl.classification_report(y_lab, pa_lab, classes)
    res["field_adapted"] = {"field_test": ad_f, "lab_test": ad_lab}
    dl.save_checkpoint(Path(a.cnn).parent / "field_adapted" / "model.pt", model, meta["arch"], classes, meta["img_size"])
    model, meta = dl.load_checkpoint(Path(a.cnn) / "model.pt")   # back to the lab model for the figures

    sc = [short(c) for c in classes]
    dl.plot_confusion(knn_rep["confusion_matrix"], sc, out / "confusion_knn_lab.png", "kNN - lab test set")
    dl.plot_confusion(cnn_rep["confusion_matrix"], sc, out / "confusion_cnn_lab.png", f"{meta['arch']} CNN - lab test set")
    dl.plot_confusion(cnn_f["confusion_matrix"], sc, out / "confusion_cnn_field.png", "CNN - field photos (PlantDoc)")
    dl.plot_confusion(ad_f["confusion_matrix"], sc, out / "confusion_cnn_field_adapted.png", "CNN + field-adapted head - field photos")

    # ---- Grad-CAM: one lab test leaf per class
    test = [r for r in rows if r["split"] == "test"]
    ims, labs = [], []
    for c in classes:
        r = next(r for r in test if r["label"] == c)
        vis, pred, pr = cam_image(model, meta, r["path"])
        ims.append(vis); labs.append(f"true {short(c)}\npred {short(classes[pred])} {pr:.2f}")
    cv2.imwrite(str(out / "gradcam_lab.jpg"), tile(ims, labs), [cv2.IMWRITE_JPEG_QUALITY, 88])
    # field photos: first 5 right and 5 wrong
    right = [r for r, p in zip(ftest, pc.argmax(1)) if classes.index(r["label"]) == p][:5]
    wrong = [r for r, p in zip(ftest, pc.argmax(1)) if classes.index(r["label"]) != p][:5]
    ims, labs = [], []
    for r in right + wrong:
        vis, pred, pr = cam_image(model, meta, r["path"])
        ims.append(vis); labs.append(f"true {short(r['label'])}\npred {short(classes[pred])} {pr:.2f}")
    cv2.imwrite(str(out / "gradcam_field.jpg"), tile(ims, labs), [cv2.IMWRITE_JPEG_QUALITY, 88])
    # lab errors
    p_lab = np.load(Path(a.cnn) / "test_probs.npy")
    errs = [(r, int(p.argmax()), float(p.max())) for r, p in zip(test, p_lab) if classes.index(r["label"]) != p.argmax()]
    errs.sort(key=lambda t: -t[2])
    ims = [cv2.imread(r["path"]) for r, _, _ in errs[:10]]
    labs = [f"true {short(r['label'])}\npred {short(classes[p])} {pr:.2f}" for r, p, pr in errs[:10]]
    if ims:
        cv2.imwrite(str(out / "errors_lab.jpg"), tile(ims, labs), [cv2.IMWRITE_JPEG_QUALITY, 88])

    # ---- tables
    md = ["### Overall", "",
          metrics_table([("kNN (colour + LBP + GLCM)", "lab (PlantVillage)", knn_rep),
                         (f"{meta['arch']} CNN (transfer)", "lab (PlantVillage)", cnn_rep),
                         ("kNN (colour + LBP + GLCM)", "field (PlantDoc)", knn_f),
                         (f"{meta['arch']} CNN (transfer)", "field (PlantDoc)", cnn_f),
                         ("CNN + field-adapted head", "field (PlantDoc)", ad_f),
                         ("CNN + field-adapted head", "lab (PlantVillage)", ad_lab)]),
          "", f"**Accuracy delta, CNN - kNN, lab test set: {cnn_rep['accuracy'] - knn_rep['accuracy']:+.3f}** "
          f"({cnn_rep['n']} test photos of leaves never seen in training).", ""]
    if "frozen_backbone_test" in cnn_rep:
        fb = cnn_rep["frozen_backbone_test"]
        md += [f"Frozen backbone + new head only: accuracy {fb['accuracy']:.3f}, macro-F1 {fb['macro_f1']:.3f}; "
               f"after fine-tuning the last block: {cnn_rep['accuracy']:.3f} / {cnn_rep['macro_f1']:.3f}.", ""]
    md += ["### Recall per class", "", "| class | test photos (lab) | kNN lab | CNN lab | field photos | kNN field | CNN field | CNN adapted, field |",
           "|---|---|---|---|---|---|---|---|"]
    for i, c in enumerate(classes):
        nf = int((y_f == i).sum())
        f = lambda r: f"{r['per_class'][c]['recall']:.2f}" if nf else "-"
        md.append(f"| {short(c)} | {cnn_rep['per_class'][c]['support']} | {knn_rep['per_class'][c]['recall']:.2f} | "
                  f"{cnn_rep['per_class'][c]['recall']:.2f} | {nf} | {f(knn_f)} | {f(cnn_f)} | {f(ad_f)} |")
    text = "\n".join(md) + "\n"
    (out / "results.md").write_text(text)
    slim = lambda r: {k: r[k] for k in ("n", "accuracy", "balanced_accuracy", "macro_f1", "per_class")}
    json.dump({k: {kk: slim(vv) for kk, vv in v.items()} for k, v in res.items()}, open(out / "results.json", "w"), indent=2)
    print(text)
    return res


if __name__ == "__main__":
    main()
