"""Corner-detection benchmark on real phone photos with ground truth.

    python benchmark.py -o outputs        # needs data/midv from get_data.py

Compares the corner finders on 573 real photos (MIDV-2020 and MIDV-500):
    contour   largest 4-sided contour of the Canny edge map (the brief's baseline)
    hough     Hough-line intersection of the 4 dominant edges (the stretch goal)
    combined  scanner.py default: every candidate (paper mask, edge contour,
              Hough), keep the largest one well supported by edges, then
              sub-pixel corner refinement
Metrics: corner error (largest corner distance after matching the corner
order, as % of the document diagonal), share of photos within 2 % / 5 %,
and quad IoU. A scan is usable when the error is under about 2-3 %.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # this folder, for cvcommon/

import cv2
import numpy as np

from cvcommon.docquad import WORK_SIDE, edge_map, find_corners_hough, find_page_corners, refine_corners
from cvcommon.geometry import largest_quad_contour, order_points
from cvcommon.io import resize_max

HERE = Path(__file__).resolve().parent


def detect(img: np.ndarray, method: str) -> np.ndarray | None:
    if method == "combined":
        q, _ = find_page_corners(img)
        return refine_corners(img, q)
    small, s = resize_max(img, WORK_SIDE)
    edges = edge_map(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
    q = largest_quad_contour(edges, min_area_frac=0.05) if method == "contour" else find_corners_hough(edges)
    return None if q is None else q / s


def corner_error(det: np.ndarray, gt: np.ndarray) -> float:
    det = order_points(det)
    gt = order_points(gt)
    return min(np.linalg.norm(np.roll(det, -k, 0) - gt, axis=1).max() for k in range(4))


def iou(a, b, shape) -> float:
    ma, mb = np.zeros(shape[:2], np.uint8), np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(ma, [np.asarray(a, np.int32)], 1)
    cv2.fillPoly(mb, [np.asarray(b, np.int32)], 1)
    return float((ma & mb).sum() / max((ma | mb).sum(), 1))


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(HERE / "data" / "midv"))
    ap.add_argument("-o", "--out", default=str(HERE / "outputs"))
    ap.add_argument("--learned", default=str(HERE / "runs" / "segnet" / "oof_quads.json"),
                    help="out-of-fold quads from `segnet.py cv` (added as method 'learned' if present)")
    a = ap.parse_args(argv)
    root, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    items = json.load(open(root / "annotations.json"))
    methods = ("contour", "hough", "combined")
    learned = json.load(open(a.learned)) if Path(a.learned).exists() else None
    if learned:
        methods += ("learned",)
    rows = []
    for k, it in enumerate(items):
        img = cv2.imread(str(root / it["path"]))
        gt = np.array(it["quad"], np.float32)
        diag = max(np.linalg.norm(gt[0] - gt[2]), np.linalg.norm(gt[1] - gt[3]))
        r = {"set": it["set"], "condition": it["condition"], "path": it["path"]}
        for m in methods:
            t0 = time.time()
            if m == "learned":
                p = learned[it["path"]]
                q = None if p["quad"] is None else np.array(p["quad"], np.float32)
                r[f"{m}/ms"] = p["ms"]
            else:
                q = detect(img, m)
                r[f"{m}/ms"] = 1000 * (time.time() - t0)
            if q is None:
                r[f"{m}/err"], r[f"{m}/iou"] = 100.0, 0.0
            else:
                r[f"{m}/err"] = 100 * corner_error(q, gt) / diag
                r[f"{m}/iou"] = iou(order_points(q), order_points(gt), img.shape)
                r[f"{m}/quad"] = order_points(q).tolist()
        rows.append(r)
        if k % 100 == 0:
            print(f"  {k}/{len(items)}", flush=True)
    groups = [("MIDV-2020", c) for c in ("distortion", "lightning")] + \
             [("MIDV-500", c) for c in ("table", "keyboard", "in hand", "clutter", "partly outside")]
    summ = {}
    for g in groups + [("all, except partly outside", None)]:
        rs = [r for r in rows if (g[1] is None and r["condition"] != "partly outside") or (r["set"], r["condition"]) == g]
        d = {"n": len(rs)}
        for m in methods:
            e = np.array([r[f"{m}/err"] for r in rs])
            d[m] = {"median_err_pct": float(np.median(e)), "within_2pct": float((e < 2).mean()),
                    "within_5pct": float((e < 5).mean()), "mean_iou": float(np.mean([r[f"{m}/iou"] for r in rs])),
                    "ms": float(np.mean([r[f"{m}/ms"] for r in rs]))}
        summ[" / ".join(x for x in g if x)] = d
    md = ["| photos | n | " + " | ".join(f"{m}: within 2 % / 5 %" for m in methods) + f" | {methods[-1]}: median error | {methods[-1]}: mean IoU |",
          "|---|---|" + "---|" * (len(methods) + 2)]
    for name, d in summ.items():
        md.append(f"| {name} | {d['n']} | " + " | ".join(f"{d[m]['within_2pct']:.0%} / {d[m]['within_5pct']:.0%}" for m in methods)
                  + f" | {d[methods[-1]]['median_err_pct']:.2f} % | {d[methods[-1]]['mean_iou']:.3f} |")
    text = "\n".join(md) + "\n"
    (out / "benchmark.md").write_text(text)
    json.dump({"summary": summ, "per_photo": rows}, open(out / "benchmark.json", "w"), indent=1, default=float)
    print(text)
    return summ


if __name__ == "__main__":
    main()
