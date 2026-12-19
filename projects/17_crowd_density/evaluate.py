"""Evaluate crowd counting on ShanghaiTech test sets and the Mall video.

    python evaluate.py --model runs/resnet18_B/model.pt -o outputs/eval

ShanghaiTech (test split, never used for training or model selection):
  texture    ridge regression on per-cell texture features (classical
             baseline from the brief), fitted on the training images
  blobs      scale-normalised LoG head detector; head size and threshold
             tuned on the training images
  cnn        the density network from train_cnn.py
Metrics: MAE and RMSE of the count per image (the standard crowd-counting
metrics), plus a predicted-vs-true scatter plot and example density maps.

Mall (2,000 frames of one shopping-mall camera, 13-53 people, never seen in
training: a new camera, a new place): count per frame inside the region of
interest, the count over time, and the rate-of-increase alarm compared with
the same alarm computed from the true counts. The mall's perspective map
(relative pixel size of a person at each row) gives a density per unit of
floor area, so the busiest region can be found even though people far away
look small.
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

HERE = Path(__file__).resolve().parent


def cnn_counter(model_path: Path, max_side: int = 1024):
    import torch
    from train_cnn import load_model
    torch.set_num_threads(4)
    model, scale = load_model(model_path)
    model.eval()

    def predict(img: np.ndarray) -> np.ndarray:
        f = min(1.0, max_side / max(img.shape[:2]))
        if f < 1:
            img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        h, w = img.shape[0] // 8 * 8, img.shape[1] // 8 * 8
        return dn.predict_density(model, img[:h, :w]) / scale
    return predict


def tune_blobs(train: list[dn.Sample]) -> tuple[float, float]:
    best = None
    # a wide grid: the best values must not sit on its edge
    for head in (6, 8, 10, 14, 18, 24, 32):
        for thr in (0.02, 0.04, 0.06, 0.1, 0.15, 0.2, 0.3, 0.45, 0.7, 1.0, 1.4, 2.0):
            err = []
            for s in train[::4]:
                g = cv2.imread(str(s.image), cv2.IMREAD_GRAYSCALE)
                err.append(abs(len(dn.count_blobs(g, head, thr)) - len(s.points)))
            m = float(np.mean(err))
            if best is None or m < best[0]:
                best = (m, head, thr)
    return best[1], best[2]


def scores(pred, gt):
    e = np.array(pred) - np.array(gt)
    return {"mae": float(np.abs(e).mean()), "rmse": float(np.sqrt((e ** 2).mean())),
            "mean_true": float(np.mean(gt)), "n": len(gt)}


def shanghaitech(root: Path, part: str, predict, out: Path, log) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    train = dn.load_shanghaitech(root, part, "train_data")
    test = dn.load_shanghaitech(root, part, "test_data")
    log(f"  {part}: fitting texture regressor on {len(train)} train images")
    tex = dn.TextureRegressor().fit(train)
    head, thr = tune_blobs(train)
    log(f"  blob detector tuned: head {head}px, threshold {thr}")
    gt, p_tex, p_blob, p_cnn = [], [], [], []
    examples = []
    for k, s in enumerate(test):
        img = cv2.imread(str(s.image))
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gt.append(len(s.points))
        p_tex.append(float(tex.predict_map(g).sum()))
        p_blob.append(len(dn.count_blobs(g, head, thr)))
        if predict is not None:
            D = predict(img)
            p_cnn.append(float(D.sum()))
            if k in (0, len(test) // 3, 2 * len(test) // 3):
                examples.append((img, D, len(s.points), p_cnn[-1]))
    res = {"texture": scores(p_tex, gt), "blobs": scores(p_blob, gt), "blob_params": [head, thr]}
    if p_cnn:
        res["cnn"] = scores(p_cnn, gt)
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    for name, p in (("texture", p_tex), ("blobs", p_blob), ("cnn", p_cnn)):
        if p:
            ax.scatter(gt, p, s=9, alpha=0.6, label=f"{name} (MAE {res[name]['mae']:.1f})")
    m = max(gt) * 1.05
    ax.plot([0, m], [0, m], "k--", lw=1)
    ax.set_xlabel("true count")
    ax.set_ylabel("predicted count")
    ax.set_title(f"ShanghaiTech {part.replace('_', ' ')} test ({len(gt)} images)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / f"scatter_{part}.png", dpi=120)
    plt.close(fig)
    if examples:
        fig, axes = plt.subplots(2, len(examples), figsize=(4.2 * len(examples), 6))
        for j, (img, D, t, p) in enumerate(examples):
            axes[0, j].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            axes[0, j].set_title(f"true {t}")
            axes[1, j].imshow(D, cmap="jet")
            axes[1, j].set_title(f"predicted {p:.0f}")
            for a in axes[:, j]:
                a.axis("off")
        fig.tight_layout()
        fig.savefig(out / f"examples_{part}.jpg", dpi=90)
        plt.close(fig)
    return res


def mall(root: Path, predict, out: Path, log, step: int = 2, fps: float = 2.0) -> dict:
    """Mall frames are ~2 fps; we use every `step`-th frame."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.io import loadmat
    from monitor import RateMonitor
    gt_all = loadmat(root / "mall_gt.mat")["count"].ravel().astype(float)
    pr = loadmat(root / "perspective_roi.mat")
    roi = pr["roi"][0, 0]["mask"].astype(np.uint8)
    pmap = pr["pMapN"].astype(np.float32)        # relative size of a person at each pixel
    frames = sorted((root / "frames").glob("*.jpg"))
    idx = list(range(0, len(frames), step))
    pred, gt, peak_cell = [], [], []
    area_w = 1.0 / np.maximum(pmap, 1e-3) ** 2    # floor area per pixel, up to a constant
    for k, i in enumerate(idx):
        img = cv2.imread(str(frames[i]))
        D = predict(img)
        Dfull = cv2.resize(D, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
        Dfull *= D.sum() / max(Dfull.sum(), 1e-6)
        Dfull *= roi
        pred.append(float(Dfull.sum()))
        gt.append(gt_all[i])
        # people per unit floor area on a 4x4 grid (perspective corrected)
        H, W = Dfull.shape
        cells = [(Dfull[y:y + H // 4, x:x + W // 4].sum(), (area_w[y:y + H // 4, x:x + W // 4] * roi[y:y + H // 4, x:x + W // 4]).sum())
                 for y in range(0, H - H // 4 + 1, H // 4) for x in range(0, W - W // 4 + 1, W // 4)]
        peak_cell.append(max(c / a for c, a in cells if a > 0))
        if k % 200 == 0:
            log(f"    mall {k}/{len(idx)}")
    res = scores(pred, gt)
    eff_fps = fps / step
    mons = [RateMonitor(eff_fps, window_s=60, alarm_per_min=8.0), RateMonitor(eff_fps, window_s=60, alarm_per_min=8.0)]
    rates = [[], []]
    alarms = [[], []]
    for k in range(len(idx)):
        for j, c in enumerate((pred[k], gt[k])):
            r, a = mons[j].update(k, c)
            rates[j].append(r)
            alarms[j].append(a)
    ap, at = np.array(alarms[0]), np.array(alarms[1])
    res["rate_alarm"] = {"true_alarm_frames": int(at.sum()), "predicted_alarm_frames": int(ap.sum()),
                         "agreement": float((ap == at).mean()),
                         "recall": float((ap & at).sum() / max(at.sum(), 1)),
                         "precision": float((ap & at).sum() / max(ap.sum(), 1))}
    res["rate_correlation"] = float(np.corrcoef(rates[0][30:], rates[1][30:])[0, 1])
    t = np.arange(len(idx)) / eff_fps / 60
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True)
    axes[0].plot(t, gt, "k-", lw=1.5, label="true count")
    axes[0].plot(t, pred, "-", lw=1.2, label=f"predicted (MAE {res['mae']:.1f})")
    axes[0].set_ylabel("people in view")
    axes[0].legend(fontsize=8)
    axes[1].plot(t, rates[1], "k-", lw=1.5, label="from true counts")
    axes[1].plot(t, rates[0], "-", lw=1.2, label="from predicted counts")
    axes[1].axhline(8, color="r", ls="--", lw=1, label="alarm: +8 people / min")
    axes[1].set_ylabel("rate (people / min)")
    axes[1].set_xlabel("minutes")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "mall_counts.png", dpi=120)
    plt.close(fig)
    # one annotated frame
    i = idx[len(idx) // 2]
    img = cv2.imread(str(frames[i]))
    D = predict(img)
    heat = cv2.applyColorMap(cv2.normalize(cv2.resize(D, (img.shape[1], img.shape[0])), None, 0, 255,
                                           cv2.NORM_MINMAX).astype(np.uint8), cv2.COLORMAP_JET)
    vis = cv2.addWeighted(img, 0.6, heat, 0.4, 0)
    cv2.putText(vis, f"true {gt_all[i]:.0f}  predicted {pred[len(idx) // 2]:.0f}", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(out / "mall_frame.jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(HERE / "data"))
    ap.add_argument("--model", help="density model from train_cnn.py (part B)")
    ap.add_argument("--model-a", help="optional model trained on part A")
    ap.add_argument("-o", "--out", default=str(HERE / "outputs" / "eval"))
    a = ap.parse_args(argv)
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = lambda s: print(s, flush=True)
    res = {}
    pb = cnn_counter(Path(a.model)) if a.model else None
    res["part_B"] = shanghaitech(data / "ShanghaiTech", "part_B", pb, out, log)
    log(json.dumps(res["part_B"]))
    pa = cnn_counter(Path(a.model_a)) if a.model_a else pb
    res["part_A"] = shanghaitech(data / "ShanghaiTech", "part_A", pa, out, log)
    res["part_A"]["cnn_trained_on"] = "part_A" if a.model_a else "part_B"
    log(json.dumps(res["part_A"]))
    if pb is not None:
        res["mall"] = mall(data / "mall", pb, out, log)
        log(json.dumps(res["mall"]))
    json.dump(res, open(out / "results.json", "w"), indent=1)
    md = ["| test set | texture MAE / RMSE | LoG blobs MAE / RMSE | CNN MAE / RMSE | mean true count |", "|---|---|---|---|---|"]
    for part in ("part_B", "part_A"):
        r = res[part]
        c = f"{r['cnn']['mae']:.1f} / {r['cnn']['rmse']:.1f}" if "cnn" in r else "-"
        md.append(f"| ShanghaiTech {part.replace('_', ' ')} | {r['texture']['mae']:.1f} / {r['texture']['rmse']:.1f} | "
                  f"{r['blobs']['mae']:.1f} / {r['blobs']['rmse']:.1f} | {c} | {r['texture']['mean_true']:.0f} |")
    if "mall" in res:
        m = res["mall"]
        md.append(f"| Mall (new camera, no training) | - | - | {m['mae']:.1f} / {m['rmse']:.1f} | {m['mean_true']:.0f} |")
    (out / "results.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
