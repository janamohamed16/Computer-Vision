"""Evaluate HDR merge + tone mapping on real hand-held phone brackets.

    python get_data.py                    # MEFLUT test brackets -> data/meflut
    python realhdr.py -o outputs/real      # all scenes (or --n 40)

Each scene is a hand-held phone bracket, 1 EV apart (0.jpg brightest).
There is no "true" HDR image for real scenes, so we use the standard
no-reference score for exposure fusion, MEF-SSIM (Ma, Zeng & Wang, IEEE TIP
2015): for every 8x8 patch it builds the "ideal" patch from the inputs (the
highest local contrast any exposure has, with the structure of the
best-exposed ones) and measures how well the result keeps it; 1.0 = all
detail of every exposure kept. We also report the share of blown-out and
crushed pixels and the run time.

Compared:
  best single      the one input frame with the highest MEF-SSIM (what a
                   phone without HDR would give, at best)
  mertens          exposure fusion (Mertens et al. 2007, OpenCV), no HDR step
  merge+reinhard   linearise (Debevec-Malik camera response), weighted
                   radiance merge, Reinhard global tone curve
  merge+durand     same merge, Durand-Dorsey local tone mapping
  merge+durand, aligned + deghost   MTB alignment and ghost masks first
                   (hand-held brackets move; people and cars move more)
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

import hdr

HERE = Path(__file__).resolve().parent


def _patches(g: np.ndarray, size: int = 8, stride: int = 4) -> np.ndarray:
    H, W = g.shape
    ys = np.arange(0, H - size + 1, stride)
    xs = np.arange(0, W - size + 1, stride)
    idx_y = ys[:, None, None, None] + np.arange(size)[None, None, :, None]
    idx_x = xs[None, :, None, None] + np.arange(size)[None, None, None, :]
    return g[idx_y, idx_x].reshape(len(ys) * len(xs), size * size)


def mef_ssim(inputs: list[np.ndarray], fused: np.ndarray, scales: int = 3) -> float:
    """MEF-SSIM (Ma et al. 2015), grey level, product over `scales` dyadic scales."""
    C = (0.03 * 255) ** 2 / 2
    score = 1.0
    ins = [cv2.cvtColor(i, cv2.COLOR_BGR2GRAY).astype(np.float64) for i in inputs]
    f = cv2.cvtColor(fused, cv2.COLOR_BGR2GRAY).astype(np.float64)
    for s in range(scales):
        X = np.stack([_patches(i) for i in ins])                  # (K, P, N)
        Y = _patches(f)
        Xc = X - X.mean(2, keepdims=True)
        c = np.linalg.norm(Xc, axis=2)                              # (K, P) contrast
        c_hat = c.max(0)
        w = c ** 4                                                  # structure weights
        s_bar = (w[..., None] * Xc / np.maximum(c[..., None], 1e-8)).sum(0) / np.maximum(w.sum(0)[:, None], 1e-12)
        s_hat = s_bar / np.maximum(np.linalg.norm(s_bar, axis=1, keepdims=True), 1e-8)
        x_hat = c_hat[:, None] * s_hat
        Yc = Y - Y.mean(1, keepdims=True)
        N = X.shape[2] - 1
        q = (2 * (x_hat * Yc).sum(1) + C * N) / ((x_hat ** 2).sum(1) + (Yc ** 2).sum(1) + C * N)
        score *= float(q.mean())
        ins = [cv2.pyrDown(i) for i in ins]
        f = cv2.pyrDown(f)
    return score


def load_scene(d: Path):
    frames = sorted(d.glob("*.jpg"), key=lambda p: int(p.stem))
    imgs = [cv2.imread(str(p)) for p in frames]
    times = np.array([2.0 ** -k for k in range(len(imgs))], np.float32)   # 1 EV apart, 0 = longest
    return imgs, times


def run_methods(imgs, times):
    out, t = {}, {}
    small = [cv2.resize(i, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA) for i in imgs]
    t0 = time.time()
    crf = hdr.calibrate_response(small, times)
    t_crf = time.time() - t0
    t0 = time.time(); out["mertens"] = hdr.mertens(imgs); t["mertens"] = time.time() - t0
    t0 = time.time()
    E = hdr.merge_radiance(imgs, times, crf)
    t_merge = time.time() - t0 + t_crf
    t0 = time.time(); out["merge+reinhard"] = hdr.reinhard(E); t["merge+reinhard"] = t_merge + time.time() - t0
    t0 = time.time(); out["merge+durand"] = hdr.durand(E); t["merge+durand"] = t_merge + time.time() - t0
    t0 = time.time()
    al = hdr.align(imgs)
    E2 = hdr.merge_radiance(al, times, crf, deghost=True)
    out["merge+durand, aligned + deghost"] = hdr.durand(E2)
    t["merge+durand, aligned + deghost"] = t_crf + time.time() - t0
    return out, t, al


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(HERE / "data" / "meflut"))
    ap.add_argument("-o", "--out", default=str(HERE / "outputs" / "real"))
    ap.add_argument("--n", type=int, default=0, help="number of scenes (0 = all)")
    ap.add_argument("--visuals", default="0,12,40,77", help="scene ids to save as images")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    scenes = sorted((p for p in Path(a.data).iterdir() if p.is_dir()), key=lambda p: int(p.name))
    if a.n:
        scenes = scenes[:a.n]
    vis = set(a.visuals.split(","))
    rows = []
    for k, d in enumerate(scenes):
        imgs, times = load_scene(d)
        if len(imgs) < 3 or any(i.shape != imgs[0].shape for i in imgs):
            continue
        res, tm, aligned = run_methods(imgs, times)
        # MEF-SSIM at half size (the metric is defined on the inputs' detail scale)
        sm = lambda x: cv2.resize(x, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        ins = [sm(i) for i in imgs]
        singles = [mef_ssim(ins, i) for i in ins]
        b = int(np.argmax(singles))
        row = {"scene": d.name, "frames": len(imgs), "best_single_frame": b,
               "mef_ssim": {"best single": singles[b]}, "clipped_high": {}, "clipped_low": {}, "seconds": tm}
        row["clipped_high"]["best single"], row["clipped_low"]["best single"] = hdr.clipped_fraction(imgs[b])
        for m, img in res.items():
            # the deghosted result is judged against the aligned inputs it was made from
            ref = [sm(i) for i in aligned] if "aligned" in m else ins
            row["mef_ssim"][m] = mef_ssim(ref, sm(img))
            row["clipped_high"][m], row["clipped_low"][m] = hdr.clipped_fraction(img)
        rows.append(row)
        print(f"{k + 1}/{len(scenes)} scene {d.name}: " + ", ".join(f"{m} {v:.3f}" for m, v in row["mef_ssim"].items()),
              flush=True)
        if d.name in vis:
            h = 300
            tile = lambda im, txt: cv2.putText(cv2.resize(im, (int(im.shape[1] * h / im.shape[0]), h)), txt, (8, 22),
                                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
            top = np.hstack([tile(i, f"input {j}") for j, i in enumerate(imgs)])
            bot = np.hstack([tile(imgs[b], "best single")] + [tile(v, m.replace(", aligned + deghost", " +deghost"))
                                                              for m, v in res.items()])
            w = max(top.shape[1], bot.shape[1])
            pad = lambda x: np.pad(x, ((0, 0), (0, w - x.shape[1]), (0, 0)))
            cv2.imwrite(str(out / f"scene_{d.name}.jpg"), np.vstack([pad(top), pad(bot)]), [cv2.IMWRITE_JPEG_QUALITY, 85])
            cv2.imwrite(str(out / f"scene_{d.name}_durand.jpg"), res["merge+durand, aligned + deghost"],
                        [cv2.IMWRITE_JPEG_QUALITY, 90])
        json.dump(rows, open(out / "per_scene.json", "w"), indent=1)
    methods = list(rows[0]["mef_ssim"])
    summ = {m: {"mef_ssim_mean": float(np.mean([r["mef_ssim"][m] for r in rows])),
                "mef_ssim_median": float(np.median([r["mef_ssim"][m] for r in rows])),
                "wins": int(sum(max(r["mef_ssim"], key=r["mef_ssim"].get) == m for r in rows)),
                "clipped_high_pct": 100 * float(np.mean([r["clipped_high"][m] for r in rows])),
                "clipped_low_pct": 100 * float(np.mean([r["clipped_low"][m] for r in rows])),
                "seconds": float(np.mean([r["seconds"].get(m, 0.0) for r in rows]))} for m in methods}
    # "hard" scenes: the best single frame still clips more than 2 % of pixels,
    # i.e. the scene really exceeds one exposure's range
    hard = [r for r in rows if r["clipped_high"]["best single"] + r["clipped_low"]["best single"] > 0.02]
    for m in methods:
        summ[m]["hard_mef_ssim_mean"] = float(np.mean([r["mef_ssim"][m] for r in hard])) if hard else None
        summ[m]["hard_clipped_pct"] = 100 * float(np.mean([r["clipped_high"][m] + r["clipped_low"][m] for r in hard])) if hard else None
    json.dump({"scenes": len(rows), "hard_scenes": len(hard), "summary": summ}, open(out / "results.json", "w"), indent=1)
    md = [f"Results on {len(rows)} real hand-held phone brackets (MEFLUT test set).", "",
          "| method | MEF-SSIM mean | median | best on # scenes | blown-out pixels | crushed pixels | seconds / scene |",
          "|---|---|---|---|---|---|---|"]
    for m, s in summ.items():
        md.append(f"| {m} | {s['mef_ssim_mean']:.3f} | {s['mef_ssim_median']:.3f} | {s['wins']} | "
                  f"{s['clipped_high_pct']:.2f} % | {s['clipped_low_pct']:.2f} % | {s['seconds']:.1f} |")
    if hard:
        md += ["", f"High-contrast scenes only ({len(hard)} scenes where the best single frame clips > 2 % of pixels):", "",
               "| method | MEF-SSIM mean | clipped pixels |", "|---|---|---|"]
        md += [f"| {m} | {s['hard_mef_ssim_mean']:.3f} | {s['hard_clipped_pct']:.2f} % |" for m, s in summ.items()]
    (out / "results.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
