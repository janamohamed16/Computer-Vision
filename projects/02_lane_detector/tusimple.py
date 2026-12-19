"""Evaluate the classical lane detector on the TuSimple benchmark.

    python get_data.py                          # TuSimple -> data/tusimple
    python tusimple.py -o outputs/tusimple      # tune on train clips, test on the 2,782 test clips

TuSimple (2017) is US highway dashcam footage, 1280x720, daytime, in clips
of 20 frames (1 s); the 20th frame of each clip has every lane marking
labelled as x positions at fixed image rows. The public Hugging Face copy
has 233 of the 2,782 test clips and 267 of the 3,626 training clips with all
their frames; those are used here.

What is measured:
  * the official TuSimple metric (accuracy of the predicted points within
    20 px, false-positive and false-negative lane rates). Our detector only
    looks for the two lines of the car's own lane, so the official FN rate
    counts every neighbouring lane as missed; we report it for completeness.
  * the ego-lane metric that matters for lane-departure warning: for the
    two ground-truth lines nearest the car on the left and on the right,
    the share of their points we hit within 20 px, and the share of lines
    found (>= 85 % of points hit, the official rule).
  * lane-departure: the car's offset from the lane centre (metres, assuming
    a 3.7 m US lane) from our lines vs from the ground-truth lines.

Settings compared:
  default         the detector as shipped (parameters set by hand)
  tuned           ROI, Canny and Hough parameters chosen by grid search on
                  the training clips (TuSimple train split), then frozen
  tuned + video   the same, run over all 20 frames of each clip so the
                  temporal smoothing (EMA + hold-last-fit) can help
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # this folder, for cvcommon/

import cv2
import numpy as np

from lanes import LaneConfig, LaneDetector

HERE = Path(__file__).resolve().parent
LANE_W = 3.7          # US interstate lane width (m)


def load_labels(paths: list[Path]) -> list[dict]:
    out = []
    for p in paths:
        out += [json.loads(line) for line in open(p)]
    return out


def ego_lanes(lab: dict, width: int = 1280):
    """Indices of the GT lanes just left and right of the image centre (at the bottom)."""
    ys = np.array(lab["h_samples"], np.float64)
    best_l = best_r = None
    for i, xs in enumerate(lab["lanes"]):
        xs = np.array(xs, np.float64)
        ok = xs >= 0
        if ok.sum() < 5:
            continue
        # extrapolate the lane linearly to the bottom row
        a, b = np.polyfit(ys[ok][-10:], xs[ok][-10:], 1)
        xb = a * 719 + b
        if xb < width / 2 and (best_l is None or xb > best_l[1]):
            best_l = (i, xb)
        if xb >= width / 2 and (best_r is None or xb < best_r[1]):
            best_r = (i, xb)
    return (None if best_l is None else best_l[0]), (None if best_r is None else best_r[0]), \
        (None if best_l is None else best_l[1]), (None if best_r is None else best_r[1])


def lane_accuracy(pred_x: np.ndarray, gt_x: np.ndarray, ys: np.ndarray, thr: float = 20.0) -> float:
    """Official TuSimple point accuracy: threshold scaled by the lane's angle."""
    ok = gt_x >= 0
    if ok.sum() < 2:
        return 0.0
    k = np.polyfit(ys[ok], gt_x[ok], 1)[0]                 # dx/dy
    t = thr / np.cos(np.arctan(k))
    hit = (np.abs(pred_x[ok] - gt_x[ok]) < t) & (pred_x[ok] >= 0)
    return float(hit.mean())


def sample(fit, ys: np.ndarray, y_top: float, h: int = 720, y_min: float | None = None) -> np.ndarray:
    """x of a fitted line at the label rows; rows above y_min (default: the ROI top) are left out (-2)."""
    if fit is None:
        return np.full(len(ys), -2.0)
    x = np.polyval(fit, ys)
    y_min = y_top * h if y_min is None else y_min
    x[(ys < y_min) | (x < 0) | (x >= 1280)] = -2
    return x


def horizon_row(left, right, y_top: float, h: int = 720) -> float | None:
    """Row just below the vanishing point where the two fitted lines meet.

    The detector only looks below the ROI top, but straight lane lines keep
    going up to the vanishing point; extending them there covers the far
    part of the lane that TuSimple labels too. Stops 12 px short of the
    crossing, where the two lines are too close to tell apart."""
    if left is None or right is None or len(left) != 2 or len(right) != 2 or left[0] == right[0]:
        return None
    yv = (right[1] - left[1]) / (left[0] - right[0])
    if not (0.2 * h < yv < y_top * h):
        return None
    return yv + 12


def evaluate_clip(args):
    root, lab, cfg_d, video, extend = args
    cfg = LaneConfig(**cfg_d)
    det = LaneDetector(cfg)
    clip = Path(lab["raw_file"]).parent
    frames = [root / clip / f"{i}.jpg" for i in range(1, 21)] if video else [root / lab["raw_file"]]
    r = None
    for f in frames:
        img = cv2.imread(str(f))
        if img is None:
            continue
        r = det.process(img)
    ys = np.array(lab["h_samples"], np.float64)
    y_min = horizon_row(r.left, r.right, cfg.y_top) if (extend and r is not None) else None
    preds = [sample(r.left if r else None, ys, cfg.y_top, y_min=y_min),
             sample(r.right if r else None, ys, cfg.y_top, y_min=y_min)]
    preds = [p for p in preds if (p >= 0).sum() > 0]
    gts = [np.array(x, np.float64) for x in lab["lanes"]]
    # official metric (greedy best match per GT lane, as in the TuSimple script)
    accs = [max([lane_accuracy(p, g, ys) for p in preds] or [0.0]) for g in gts]
    matched = sum(a >= 0.85 for a in accs)
    off = {"acc": float(np.mean(accs)) if accs else 0.0,
           "fp": (len(preds) - matched) / max(len(preds), 1) if preds else 0.0,
           "fn": (len(gts) - matched) / max(len(gts), 1)}
    # ego lane
    il, ir, xl, xr = ego_lanes(lab)
    ego = {}
    for side, idx, p in (("left", il, sample(r.left if r else None, ys, cfg.y_top, y_min=y_min)),
                         ("right", ir, sample(r.right if r else None, ys, cfg.y_top, y_min=y_min))):
        if idx is None:
            continue
        a = lane_accuracy(p, gts[idx], ys)
        ego[side] = a
    gt_off = pred_off = None
    if xl is not None and xr is not None:
        gt_off = (640 - (xl + xr) / 2) * LANE_W / (xr - xl)
    if r is not None and r.left is not None and r.right is not None:
        pl, pr = np.polyval(r.left, 719), np.polyval(r.right, 719)
        if pr > pl:
            pred_off = (640 - (pl + pr) / 2) * LANE_W / (pr - pl)
    return {"clip": str(clip), "official": off, "ego": ego, "gt_offset": gt_off, "pred_offset": pred_off,
            "pred_left": preds[0].tolist() if r is not None and r.left is not None else None}


def run(root: Path, labels: list[dict], cfg: LaneConfig, video: bool, workers: int = 3,
        extend: bool = False) -> list[dict]:
    args = [(root, lab, asdict(cfg), video, extend) for lab in labels]
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(evaluate_clip, args, chunksize=8))


def summarize(res: list[dict]) -> dict:
    ego = [v for r in res for v in r["ego"].values()]
    offs = [(r["gt_offset"], r["pred_offset"]) for r in res if r["gt_offset"] is not None]
    both = [o for o in offs if o[1] is not None]
    err = np.array([abs(g - p) for g, p in both]) if both else np.array([np.nan])
    gt_dep = np.array([abs(g) > 0.25 * LANE_W / 2 for g, _ in both])
    pr_dep = np.array([abs(p) > 0.25 * LANE_W / 2 for _, p in both])
    return {"clips": len(res),
            "official_accuracy": float(np.mean([r["official"]["acc"] for r in res])),
            "official_fp": float(np.mean([r["official"]["fp"] for r in res])),
            "official_fn": float(np.mean([r["official"]["fn"] for r in res])),
            "ego_point_accuracy": float(np.mean(ego)),
            "ego_lines_found": float(np.mean([a >= 0.85 for a in ego])),
            "both_lines_output": len(both) / max(len(offs), 1),
            "offset_mae_m": float(np.nanmean(err)), "offset_median_err_m": float(np.nanmedian(err)),
            "departure_agreement": float((gt_dep == pr_dep).mean()) if both else None}


def tune(root: Path, labels: list[dict], log) -> LaneConfig:
    base = LaneConfig(smoothing=0.0)
    grid = {"roi_top": [0.55, 0.6, 0.64], "canny": [(30, 90), (50, 150), (80, 200)],
            "hough_threshold": [15, 25, 40], "min_abs_slope": [0.3, 0.5]}
    best, best_cfg = -1, base
    for top, (lo, hi), ht, ms in itertools.product(*grid.values()):
        roi = ((0.0, 1.0), (0.42, top), (0.58, top), (1.0, 1.0))
        cfg = replace(base, roi=roi, y_top=top + 0.02, canny_low=lo, canny_high=hi, hough_threshold=ht, min_abs_slope=ms)
        s = summarize(run(root, labels, cfg, video=False))
        if s["ego_point_accuracy"] > best:
            best, best_cfg = s["ego_point_accuracy"], cfg
            log(f"    roi_top {top} canny {lo}/{hi} hough {ht} slope {ms}: ego acc {best:.4f}")
    return best_cfg


def visual(root: Path, labels: list[dict], cfg: LaneConfig, path: Path, n: int = 6):
    tiles = []
    rng = np.random.default_rng(3)
    for lab in [labels[i] for i in rng.choice(len(labels), n, replace=False)]:
        det = LaneDetector(cfg)
        clip = Path(lab["raw_file"]).parent
        for i in range(1, 21):
            img = cv2.imread(str(root / clip / f"{i}.jpg"))
            r = det.process(img)
        out = det.draw(img, r)
        ys = lab["h_samples"]
        for xs in lab["lanes"]:
            for x, y in zip(xs, ys):
                if x >= 0:
                    cv2.circle(out, (int(x), int(y)), 4, (0, 255, 0), -1)
        tiles.append(cv2.resize(out, (640, 360), interpolation=cv2.INTER_AREA))
    rows = [np.hstack(tiles[i:i + 2]) for i in range(0, n, 2)]
    cv2.imwrite(str(path), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(HERE / "data" / "tusimple"))
    ap.add_argument("-o", "--out", default=str(HERE / "outputs" / "tusimple"))
    ap.add_argument("--tune-clips", type=int, default=400)
    ap.add_argument("--reuse-tuned", action="store_true", help="load tuned_config.json instead of re-running the grid search")
    a = ap.parse_args(argv)
    root, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = lambda s: print(s, flush=True)
    # the Hugging Face copy holds every label but only ~8 % of the clips
    # (233 test, 267 train); we keep the clips whose 20 frames are all present
    have = lambda l: all((root / Path(l["raw_file"]).parent / f"{i}.jpg").exists() for i in range(1, 21))
    train = [l for l in load_labels(sorted(root.glob("label_data_*.json"))) if have(l)]
    test = [l for l in load_labels([root / "test_label.json"]) if have(l)]
    log(f"{len(train)} train clips, {len(test)} test clips")
    rng = np.random.default_rng(0)
    tune_set = [train[i] for i in rng.choice(len(train), min(a.tune_clips, len(train)), replace=False)]
    results = {}
    t0 = time.time()
    if a.reuse_tuned and (out / "tuned_config.json").exists():
        d = json.load(open(out / "tuned_config.json"))
        d["roi"] = tuple(tuple(p) for p in d["roi"])
        tuned = LaneConfig(**d)
    else:
        log("grid search on training clips")
        tuned = tune(root, tune_set, log)
    json.dump({k: v for k, v in asdict(tuned).items()}, open(out / "tuned_config.json", "w"), indent=1)
    for name, cfg, video, ext in (("default", LaneConfig(smoothing=0.0), False, False), ("tuned", tuned, False, False),
                                  ("tuned + video", replace(tuned, smoothing=0.75), True, False),
                                  ("tuned + video + extended to horizon", replace(tuned, smoothing=0.75), True, True)):
        res = run(root, test, cfg, video, extend=ext)
        s = summarize(res)
        by_date = {}
        for d in ("0530", "0531", "0601"):
            by_date[d] = summarize([r for r in res if f"/{d}/" in r["clip"]])["ego_point_accuracy"]
        s["ego_point_accuracy_by_date"] = by_date
        results[name] = s
        log(f"  {name}: {json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()})}  ({time.time() - t0:.0f}s)")
        json.dump(results, open(out / "results.json", "w"), indent=1)
    visual(root, test, replace(tuned, smoothing=0.75), out / "examples.jpg")
    md = ["| setting | ego-lane point accuracy | ego lines found | official accuracy | official FP | official FN | offset error (median) | departure warning agrees |",
          "|---|---|---|---|---|---|---|---|"]
    for k, s in results.items():
        md.append(f"| {k} | {s['ego_point_accuracy']:.1%} | {s['ego_lines_found']:.1%} | {s['official_accuracy']:.1%} | "
                  f"{s['official_fp']:.1%} | {s['official_fn']:.1%} | {s['offset_median_err_m']:.2f} m | {s['departure_agreement']:.1%} |")
    (out / "results.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
