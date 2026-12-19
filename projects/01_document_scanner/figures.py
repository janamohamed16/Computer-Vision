"""Example sheet for the README from benchmark.json: one photo per condition,
ground truth (green), the classical `combined` corners (red), the learned
corners (blue), and the scan rectified with the learned corners.

    python figures.py --bench outputs/bench/benchmark.json -o outputs/bench/examples.jpg
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # this folder, for cvcommon/

import cv2
import numpy as np

from cvcommon.geometry import order_points

HERE = Path(__file__).resolve().parent


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bench", default=str(HERE / "outputs" / "bench" / "benchmark.json"))
    ap.add_argument("--data", default=str(HERE / "data" / "midv"))
    ap.add_argument("-o", "--out", default=str(HERE / "outputs" / "bench" / "examples.jpg"))
    a = ap.parse_args(argv)
    rows = json.load(open(a.bench))["per_photo"]
    gt = {p["path"]: p["quad"] for p in json.load(open(Path(a.data) / "annotations.json"))}
    seen, tiles = set(), []
    for r in rows:
        key = (r["set"], r["condition"])
        if key in seen or r.get("learned/quad") is None or r["learned/err"] > 3:
            continue
        seen.add(key)
        img = cv2.imread(str(Path(a.data) / r["path"]))
        t = max(2, img.shape[0] // 300)
        cv2.polylines(img, [np.int32(gt[r["path"]])], True, (0, 255, 0), t)
        if r.get("combined/quad") is not None:
            cv2.polylines(img, [np.int32(r["combined/quad"])], True, (0, 0, 255), t)
        q = order_points(np.float32(r["learned/quad"]))
        cv2.polylines(img, [np.int32(q)], True, (255, 0, 0), t)
        w = int(max(np.linalg.norm(q[0] - q[1]), np.linalg.norm(q[2] - q[3])))
        h = int(max(np.linalg.norm(q[0] - q[3]), np.linalg.norm(q[1] - q[2])))
        scan = cv2.warpPerspective(cv2.imread(str(Path(a.data) / r["path"])),
                                   cv2.getPerspectiveTransform(q, np.float32([[0, 0], [w, 0], [w, h], [0, h]])), (w, h))
        H = 300
        a_ = cv2.resize(img, (int(H * img.shape[1] / img.shape[0]), H))
        b_ = cv2.resize(scan, (int(H * w / h), H))
        row = np.hstack([a_, np.full((H, 6, 3), 255, np.uint8), b_])
        bar = np.full((30, row.shape[1], 3), 255, np.uint8)
        cv2.putText(bar, f"{r['set']} {r['condition']}: classical {r['combined/err']:.0f}%, learned {r['learned/err']:.1f}%",
                    (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        tiles.append(np.vstack([bar, row]))
    W = max(x.shape[1] for x in tiles)
    tiles = [cv2.copyMakeBorder(x, 0, 6, 0, W - x.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for x in tiles]
    # two columns
    half = (len(tiles) + 1) // 2
    cols = [np.vstack(tiles[:half]), np.vstack(tiles[half:])]
    Hm = max(c.shape[0] for c in cols)
    cols = [cv2.copyMakeBorder(c, 0, Hm - c.shape[0], 0, 10, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for c in cols]
    cv2.imwrite(a.out, np.hstack(cols), [cv2.IMWRITE_JPEG_QUALITY, 82])
    print("wrote", a.out)


if __name__ == "__main__":
    main()
