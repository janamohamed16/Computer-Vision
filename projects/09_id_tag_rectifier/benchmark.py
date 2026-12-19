"""Benchmark on real photos: corner detection, rectification and OCR of the
date of birth, with and without the ISP correction stage.

    python benchmark.py -o outputs            # needs data/midv from get_data.py

For each of the 276 MIDV-2020 photos (31 document types):
  1. find the 4 card corners (``cvcommon.docquad``) and score them against the
     ground truth (corner error as % of the card diagonal, and quad IoU);
  2. rectify the card to its template size with the detected corners (and,
     as an upper bound, with the ground-truth corners);
  3. crop the date-of-birth box (known from the template) and read it with
     Tesseract under three pre-processing settings:
        raw       grey-scale crop of the rectified card, nothing else
        isp       white balance -> illumination flattening -> CLAHE (rectifier.isp_correct)
        isp+bin   the same, then Otsu binarisation
  4. score the date: character accuracy on the digits and exact match.

Orientation: a card can be held upside down or sideways, and the corner
detector cannot tell which corner is "top-left". The benchmark picks the
cyclic order of the detected corners that best matches the ground truth
(a real app would use the MRZ or OCR confidence). This only affects the OCR
step; the corner errors do not depend on it.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # this folder, for cvcommon/

import cv2
import numpy as np

from cvcommon.docquad import find_page_corners, refine_corners
from cvcommon.geometry import order_points
from rectifier import clahe, flatten_illumination, levenshtein, white_balance

HERE = Path(__file__).resolve().parent
VARIANTS = ("raw", "isp", "isp+bin")


def align_to(q: np.ndarray, ref: np.ndarray) -> tuple[np.ndarray, float]:
    """Cyclic shift of q (ordered TL,TR,BR,BL) that best matches ref; returns (q, max corner dist)."""
    best, bd = q, 1e18
    for k in range(4):
        s = np.roll(q, -k, axis=0)
        d = np.linalg.norm(s - ref, axis=1).max()
        if d < bd:
            best, bd = s, d
    return best, float(bd)


def quad_iou(a: np.ndarray, b: np.ndarray, shape) -> float:
    h, w = shape[:2]
    ma, mb = np.zeros((h, w), np.uint8), np.zeros((h, w), np.uint8)
    cv2.fillPoly(ma, [a.astype(np.int32)], 1)
    cv2.fillPoly(mb, [b.astype(np.int32)], 1)
    return float((ma & mb).sum() / max((ma | mb).sum(), 1))


def dob_crop(card: np.ndarray, quad, pad=(0.12, 0.45)) -> np.ndarray:
    q = np.array(quad, np.float32)
    x0, y0 = q.min(0); x1, y1 = q.max(0)
    w, h = x1 - x0, y1 - y0
    x0, x1 = int(max(0, x0 - pad[0] * w)), int(min(card.shape[1], x1 + pad[0] * w))
    y0, y1 = int(max(0, y0 - pad[1] * h)), int(min(card.shape[0], y1 + pad[1] * h))
    return card[y0:y1, x0:x1]


def prep(crop: np.ndarray, variant: str) -> np.ndarray:
    if variant != "raw":
        crop = clahe(flatten_illumination(white_balance(crop)), clip=2.0, tiles=4)
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    if variant == "isp+bin":
        g = cv2.GaussianBlur(g, (3, 3), 0)
        _, g = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return g


def read_date(img: np.ndarray) -> str:
    import pytesseract
    if img is None or img.size == 0 or min(img.shape[:2]) < 8 or img.std() < 1:
        return ""                                   # degenerate crop (e.g. corners far off)
    try:
        txt = pytesseract.image_to_string(img, config="--psm 7 -c tessedit_char_whitelist=0123456789./-")
    except pytesseract.TesseractError:              # tesseract can crash on odd crops; count as unread
        return ""
    return txt.strip()


def digits(s: str) -> str:
    return re.sub(r"\D", "", s)


def score(pred: str, truth: str) -> tuple[float, bool]:
    p, t = digits(pred), digits(truth)
    # the date may be read with neighbouring text; keep the best-matching window
    if len(p) > len(t):
        p = min((p[i:i + len(t)] for i in range(len(p) - len(t) + 1)), key=lambda c: levenshtein(c, t))
    acc = max(0.0, 1 - levenshtein(p, t) / max(len(t), 1))
    return acc, p == t


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(HERE / "data" / "midv"))
    ap.add_argument("-o", "--out", default=str(HERE / "outputs"))
    ap.add_argument("--quads", help="corners from a learned detector: project 01's oof_quads.json "
                    "(out-of-fold predictions of its segmentation network on these same photos)")
    a = ap.parse_args(argv)
    learned = load_learned(a.quads) if a.quads else None
    root, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ann = json.load(open(root / "annotations.json"))
    templates = {int(k): v for k, v in ann["templates"].items()}
    rows, examples = [], []
    for k, p in enumerate(ann["photos"]):
        img = cv2.imread(str(root / p["path"]))
        gt = np.array(p["card_quad"], np.float32)
        diag = float(np.linalg.norm(gt[0] - gt[2]))
        det, method = find_page_corners(img)
        det = order_points(refine_corners(img, det))
        det_al, err = align_to(det, gt)
        t = templates[p["template_id"]]
        W, H = t["size"]
        dst = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
        r = {"subset": p["subset"], "doc": p["template_name"], "method": method,
             "corner_err_pct": 100 * err / diag, "iou": quad_iou(det_al, gt, img.shape)}
        sources = [("detected", det_al), ("gt", gt)]
        if learned is not None:
            lq = learned.get(p["path"])
            if lq is None:       # the network found no document: score as a miss
                lq = np.float32([[0, 0], [img.shape[1], 0], [img.shape[1], img.shape[0]], [0, img.shape[0]]])
            lq_al, lerr = align_to(order_points(np.float32(lq)), gt)
            r["learned_corner_err_pct"], r["learned_iou"] = 100 * lerr / diag, quad_iou(lq_al, gt, img.shape)
            sources.append(("learned", lq_al))
        for src_name, quad in sources:
            card = cv2.warpPerspective(img, cv2.getPerspectiveTransform(quad.astype(np.float32), dst), (W, H))
            crop = dob_crop(card, t["dob_quad"])
            for v in VARIANTS:
                pred = read_date(prep(crop, v))
                acc, exact = score(pred, p["date_of_birth"])
                r[f"{src_name}/{v}/acc"], r[f"{src_name}/{v}/exact"] = acc, exact
                if src_name == "detected":
                    r[f"pred/{v}"] = pred
            if src_name == "detected" and p["subset"] == "lightning" and len(examples) < 6 and r["corner_err_pct"] < 3:
                examples.append((img, det_al, card, crop, {v: r[f"pred/{v}"] for v in VARIANTS}, p["date_of_birth"]))
        rows.append(r)
        if k % 50 == 0:
            print(f"  {k}/{len(ann['photos'])}", flush=True)
    res = summarise(rows)
    json.dump({"summary": res, "per_photo": rows}, open(out / "benchmark.json", "w"), indent=1)
    (out / "benchmark.md").write_text(to_md(res))
    sheet(examples, out / "lightning_examples.jpg")
    print(to_md(res))
    return res


def load_learned(path) -> dict:
    """Project 01's oof_quads.json uses its own file names for the same MIDV-2020
    photos: ``midv2020_<subset>/NNN_doc.jpg`` here is ``<subset>/<subset>_NNN_doc.jpg``."""
    out = {}
    for k, v in json.load(open(path)).items():
        folder, name = k.split("/", 1)
        if folder.startswith("midv2020_"):
            sub = folder[len("midv2020_"):]
            out[f"{sub}/{sub}_{name}"] = v["quad"]
    return out


def sources_of(rows) -> list[str]:
    return ["detected", "learned", "gt"] if "learned_iou" in rows[0] else ["detected", "gt"]


def summarise(rows) -> dict:
    res = {}
    for subset in ("distortion", "lightning", "all"):
        rs = [r for r in rows if subset == "all" or r["subset"] == subset]
        d = {"n": len(rs)}
        for src, ek, ik in (("detected", "corner_err_pct", "iou"), ("learned", "learned_corner_err_pct", "learned_iou")):
            if ek not in rs[0]:
                continue
            e = np.array([r[ek] for r in rs])
            pre = "" if src == "detected" else "learned/"
            d.update({pre + "corner_err_median_pct": float(np.median(e)),
                      pre + "corners_within_2pct": float((e < 2).mean()), pre + "corners_within_5pct": float((e < 5).mean()),
                      pre + "iou_mean": float(np.mean([r[ik] for r in rs])),
                      pre + "iou_over_0.9": float(np.mean([r[ik] > 0.9 for r in rs]))})
        for src in sources_of(rs):
            for v in VARIANTS:
                d[f"{src}/{v}/char_acc"] = float(np.mean([r[f"{src}/{v}/acc"] for r in rs]))
                d[f"{src}/{v}/exact"] = float(np.mean([r[f"{src}/{v}/exact"] for r in rs]))
        res[subset] = d
    return res


def to_md(res) -> str:
    md = ["### Corner detection", "", "| photos | corners | n | median corner error | within 2 % of diagonal | within 5 % | IoU > 0.9 | mean IoU |",
          "|---|---|---|---|---|---|---|---|"]
    for s, d in res.items():
        for name, pre in (("classical", ""), ("learned (01 segnet)", "learned/")):
            if pre + "iou_mean" not in d:
                continue
            md.append(f"| {s} | {name} | {d['n']} | {d[pre + 'corner_err_median_pct']:.2f} % | {d[pre + 'corners_within_2pct']:.1%} | "
                      f"{d[pre + 'corners_within_5pct']:.1%} | {d[pre + 'iou_over_0.9']:.1%} | {d[pre + 'iou_mean']:.3f} |")
    md += ["", "### Date-of-birth OCR (Tesseract): digit accuracy / exact date", "",
           "| photos | corners | raw | ISP (WB + flatten + CLAHE) | ISP + binarise |", "|---|---|---|---|---|"]
    names = {"detected": "classical", "learned": "learned (01 segnet)", "gt": "ground truth"}
    for s, d in res.items():
        for src in [x for x in ("detected", "learned", "gt") if f"{x}/raw/exact" in d]:
            md.append(f"| {s} | {names[src]} | " + " | ".join(
                f"{d[f'{src}/{v}/char_acc']:.1%} / {d[f'{src}/{v}/exact']:.1%}" for v in VARIANTS) + " |")
    return "\n".join(md) + "\n"


def sheet(examples, path: Path) -> None:
    tiles = []
    for img, quad, card, crop, preds, truth in examples:
        a = img.copy()
        cv2.polylines(a, [quad.astype(np.int32)], True, (0, 255, 0), 4)
        a = cv2.resize(a, (int(360 * a.shape[1] / a.shape[0]), 360))
        b = cv2.resize(card, (int(360 * card.shape[1] / card.shape[0]), 360))
        b2 = cv2.resize(clahe(flatten_illumination(white_balance(card))), (b.shape[1], 360))
        row = np.hstack([a, b, b2])
        bar = np.full((44, row.shape[1], 3), 255, np.uint8)
        txt = f"truth {truth} | raw '{preds['raw']}' | ISP '{preds['isp']}' | ISP+bin '{preds['isp+bin']}'"
        cv2.putText(bar, txt[:110], (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
        tiles.append(np.vstack([row, bar]))
    if tiles:
        w = max(t.shape[1] for t in tiles)
        tiles = [cv2.copyMakeBorder(t, 0, 6, 0, w - t.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for t in tiles]
        cv2.imwrite(str(path), np.vstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == "__main__":
    main()
