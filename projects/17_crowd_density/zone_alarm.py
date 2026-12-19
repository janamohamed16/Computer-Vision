"""Zone density alarm: which part of the scene is dangerously packed?

    python zone_alarm.py --model runs/resnet18_B/model.pt -o outputs/zones

A whole-image count says how many people are in view, not where they are
squeezed together. Crowd crushes start in one spot (a gate, a stair, a
corner), so the scene is cut into a grid of zones and every zone gets a level:
safe, caution or DANGER.

1. ShanghaiTech part B test photos (316, never used for training): 4x4 zones.
   Thresholds are set on the TRAINING photos' true zone counts: caution above
   the 80th percentile, danger above the 95th. Each test zone's level from the
   CNN density map is compared with its level from the annotated heads.
   Compared with an image-level alarm: the photo's total count against the
   80th / 95th percentiles of the training photos' totals, every zone taking
   that level. It knows how crowded the scene is, not where.

2. Mall video (new camera, never trained on): 4x4 zones inside the region of
   interest, density per unit of FLOOR area (the dataset's perspective map
   corrects for people far away looking small). Thresholds come from the first
   half of the video (calibration) and are tested on the second half:
     * "raw": the CNN's density compared with the thresholds of the true
       density, as if the model were perfect;
     * "calibrated": the predicted-density thresholds are chosen on the first
       half so the alarm fires as often as the true one there (a one-off site
       calibration that removes the model's bias on this camera).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # this folder, for cvcommon/

import cv2
import numpy as np

import density as dn
from evaluate import cnn_counter

HERE = Path(__file__).resolve().parent
LEVELS = ["safe", "caution", "DANGER"]
COLORS = [(80, 200, 80), (0, 200, 255), (0, 0, 255)]


def zone_sums_map(D: np.ndarray, g: int, weight: np.ndarray | None = None) -> np.ndarray:
    """Sum of a map over a g x g grid (fractions of the map size)."""
    H, W = D.shape
    ys, xs = np.linspace(0, H, g + 1).astype(int), np.linspace(0, W, g + 1).astype(int)
    M = D if weight is None else D * weight
    return np.array([[M[ys[i]:ys[i + 1], xs[j]:xs[j + 1]].sum() for j in range(g)] for i in range(g)])


def zone_counts_points(pts: np.ndarray, shape, g: int) -> np.ndarray:
    H, W = shape[:2]
    c = np.zeros((g, g))
    if len(pts):
        i = np.clip((pts[:, 1] / H * g).astype(int), 0, g - 1)
        j = np.clip((pts[:, 0] / W * g).astype(int), 0, g - 1)
        np.add.at(c, (i, j), 1)
    return c


def level(x, t):
    return (np.asarray(x) > t[0]).astype(int) + (np.asarray(x) > t[1]).astype(int)


def alarm_scores(pred_lv, true_lv) -> dict:
    p, t = np.ravel(pred_lv), np.ravel(true_lv)
    pd, td = p == 2, t == 2
    cm = [[int(((t == a) & (p == b)).sum()) for b in range(3)] for a in range(3)]
    return {"zones": int(len(t)), "true_danger": int(td.sum()), "predicted_danger": int(pd.sum()),
            "danger_recall": float((pd & td).sum() / max(td.sum(), 1)),
            "danger_precision": float((pd & td).sum() / max(pd.sum(), 1)),
            "level_accuracy": float((p == t).mean()),
            "danger_called_safe": int((td & (p == 0)).sum()),
            "confusion_true_rows": cm}


def shanghaitech(root: Path, predict, out: Path, g: int = 4) -> dict:
    train = dn.load_shanghaitech(root, "part_B", "train_data")
    test = dn.load_shanghaitech(root, "part_B", "test_data")
    tr = np.concatenate([zone_counts_points(s.points, cv2.imread(str(s.image)).shape, g).ravel() for s in train])
    thr = (float(np.percentile(tr, 80)), float(np.percentile(tr, 95)))
    tot = np.array([len(s.points) for s in train], float)
    thr_img = (float(np.percentile(tot, 80)), float(np.percentile(tot, 95)))
    true_lv, pred_lv, img_lv, show = [], [], [], []
    for k, s in enumerate(test):
        img = cv2.imread(str(s.image))
        t = zone_counts_points(s.points, img.shape, g)
        p = zone_sums_map(predict(img), g)
        true_lv.append(level(t, thr))
        pred_lv.append(level(p, thr))
        img_lv.append(np.full((g, g), level(p.sum(), thr_img)))
        if len(show) < 4 and (level(t, thr) == 2).any():
            show.append((img, t, p))
    res = {"thresholds_people_per_zone": thr, "thresholds_image_level": thr_img, "zone": alarm_scores(pred_lv, true_lv),
           "image_level": alarm_scores(img_lv, true_lv)}
    sheet = [draw(img, p, t, thr) for img, t, p in show]
    w = min(x.shape[1] for x in sheet)
    sheet = [cv2.resize(x, (w, int(x.shape[0] * w / x.shape[1]))) for x in sheet]
    cv2.imwrite(str(out / "zones_shanghaitech.jpg"), np.vstack([np.hstack(sheet[:2]), np.hstack(sheet[2:4])])
                if len(sheet) == 4 else np.vstack(sheet), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return res


def draw(img, p, t, thr, scale=1.0, unit="") -> np.ndarray:
    g = p.shape[0]
    vis = img.copy()
    H, W = img.shape[:2]
    ys, xs = np.linspace(0, H, g + 1).astype(int), np.linspace(0, W, g + 1).astype(int)
    over = vis.copy()
    for i in range(g):
        for j in range(g):
            lp, lt = int(level(p[i, j], thr)), int(level(t[i, j], thr))
            if lp > 0:
                cv2.rectangle(over, (xs[j], ys[i]), (xs[j + 1], ys[i + 1]), COLORS[lp], -1)
            cv2.rectangle(vis, (xs[j], ys[i]), (xs[j + 1], ys[i + 1]), (255, 255, 255), 1)
    vis = cv2.addWeighted(over, 0.35, vis, 0.65, 0)
    fs = max(0.45, W / 1600)
    for i in range(g):
        for j in range(g):
            lp, lt = int(level(p[i, j], thr)), int(level(t[i, j], thr))
            txt = f"{p[i, j] * scale:.0f}/{t[i, j] * scale:.0f}{unit}"
            cv2.putText(vis, txt, (xs[j] + 6, ys[i] + int(28 * fs * 1.6)), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 2, cv2.LINE_AA)
            if lt == 2:
                cv2.rectangle(vis, (xs[j] + 2, ys[i] + 2), (xs[j + 1] - 2, ys[i + 1] - 2), (0, 0, 255), 3)
    return vis


def mall(root: Path, predict, out: Path, g: int = 4, step: int = 2) -> dict:
    from scipy.io import loadmat
    gt = loadmat(root / "mall_gt.mat")["frame"][0]
    pr = loadmat(root / "perspective_roi.mat")
    roi = pr["roi"][0, 0]["mask"].astype(np.float32)
    pmap = pr["pMapN"].astype(np.float32)
    area = zone_sums_map(roi / np.maximum(pmap, 1e-3) ** 2, g)          # floor area per zone, relative units
    area_ok = area > 0.05 * area.max()                                    # zones that are mostly outside the ROI are skipped
    unit = area[area_ok].mean()                                           # densities in "people per average zone area"
    frames = sorted((root / "frames").glob("*.jpg"))
    idx = list(range(0, len(frames), step))
    T, P = [], []
    for i in idx:
        img = cv2.imread(str(frames[i]))
        D = predict(img)
        Df = cv2.resize(D, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
        Df *= D.sum() / max(Df.sum(), 1e-6)
        pts = gt[i]["loc"][0, 0]
        pts = pts[roi[np.clip(pts[:, 1].astype(int), 0, roi.shape[0] - 1), np.clip(pts[:, 0].astype(int), 0, roi.shape[1] - 1)] > 0]
        T.append(zone_counts_points(pts, img.shape, g) / np.maximum(area, 1e-9) * unit)
        P.append(zone_sums_map(Df * roi, g) / np.maximum(area, 1e-9) * unit)
    T, P = np.array(T)[:, area_ok], np.array(P)[:, area_ok]
    half = len(idx) // 2
    thr_true = (float(np.percentile(T[:half], 80)), float(np.percentile(T[:half], 95)))
    # site calibration: thresholds on the predicted density with the same alarm rates on the first half
    rate = [float((level(T[:half], thr_true) >= k).mean()) for k in (1, 2)]
    thr_cal = tuple(float(np.percentile(P[:half], 100 * (1 - r))) for r in rate)
    tl = level(T[half:], thr_true)
    res = {"zones_used": int(area_ok.sum()), "frames_test": int(len(idx) - half),
           "thresholds_true_density": thr_true, "thresholds_calibrated": thr_cal,
           "raw": alarm_scores(level(P[half:], thr_true), tl),
           "calibrated": alarm_scores(level(P[half:], thr_cal), tl),
           "zone_density_correlation": float(np.corrcoef(P[half:].ravel(), T[half:].ravel())[0, 1])}
    # timeline figure: the busiest zone
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    z = int(np.argmax((tl == 2).sum(0)))
    t = np.arange(len(idx) - half) * step / 2.0 / 60
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.plot(t, T[half:, z], "k-", lw=1.3, label="true density")
    ax.plot(t, P[half:, z], "-", lw=1.1, label="predicted density")
    ax.axhline(thr_true[1], color="r", ls="--", lw=1, label="danger threshold (true scale)")
    ax.axhline(thr_cal[1], color="m", ls=":", lw=1.2, label="danger threshold (calibrated)")
    ax.set_xlabel("minutes (second half of the video)")
    ax.set_ylabel("people per zone area")
    ax.set_title("Mall: the zone with the most danger alarms")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(out / "mall_zone_timeline.png", dpi=120)
    plt.close(fig)
    # one frame with the zone grid
    k = half + int(np.argmax((tl == 2).sum(1)))
    img = cv2.imread(str(frames[idx[k]]))
    Pz, Tz = np.zeros((g, g)), np.zeros((g, g))
    Pz[area_ok], Tz[area_ok] = P[k], T[k]
    vis = draw(img, Pz, Tz, thr_cal)
    vis[roi == 0] = (vis[roi == 0] * 0.4).astype(np.uint8)
    cv2.imwrite(str(out / "mall_zones_frame.jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return res


def to_md(res) -> str:
    def row(name, s):
        return (f"| {name} | {s['zones']} | {s['true_danger']} | {s['predicted_danger']} | {s['danger_recall']:.0%} | "
                f"{s['danger_precision']:.0%} | {s['danger_called_safe']} | {s['level_accuracy']:.0%} |")
    md = ["| test | zones | true DANGER | predicted DANGER | danger recall | danger precision | DANGER zones called safe | level accuracy (3 levels) |",
          "|---|---|---|---|---|---|---|---|"]
    st = res["shanghaitech"]
    md.append(row("ShanghaiTech B, zone alarm", st["zone"]))
    md.append(row("ShanghaiTech B, image-level alarm", st["image_level"]))
    m = res["mall"]
    md.append(row("Mall, raw thresholds", m["raw"]))
    md.append(row("Mall, site-calibrated", m["calibrated"]))
    return "\n".join(md) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(HERE / "data"))
    ap.add_argument("--model", default=str(HERE / "outputs" / "resnet18_B" / "model.pt"))
    ap.add_argument("-o", "--out", default=str(HERE / "outputs" / "zones"))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    predict = cnn_counter(Path(a.model))
    res = {"shanghaitech": shanghaitech(Path(a.data) / "ShanghaiTech", predict, out)}
    print(json.dumps(res["shanghaitech"], indent=1), flush=True)
    res["mall"] = mall(Path(a.data) / "mall", predict, out)
    json.dump(res, open(out / "zones.json", "w"), indent=1)
    (out / "zones.md").write_text(to_md(res))
    print(to_md(res))
    print("Mall zone density correlation", res["mall"]["zone_density_correlation"])


if __name__ == "__main__":
    main()
