"""How well does the stitcher align real photo pairs? UDIS-D benchmark.

    python get_data.py                       # 1,106 test pairs -> data/udis/testing
    python udis_eval.py -o outputs/udis      # all pairs (--n 300 for a quick run)

UDIS-D (Nie et al., TIP 2021): 1,106 pairs of 512x512 frames from moving
hand-held cameras: parallax, low texture, low light, exposure changes.
There is no ground-truth homography (real scenes are not planar), so, as in
the UDIS papers, alignment is scored by how alike the two images are where
they overlap after warping: PSNR and SSIM in the overlap region. The pairs
are split into easy / moderate / hard thirds by the PSNR of the unaligned
pair (identity warp): hard = the two frames differ most.

Compared (image 1 is warped onto image 0):
  identity      no alignment (the floor)
  orb           ORB + ratio test + RANSAC homography
  sift          SIFT + ratio test + RANSAC homography   (stitch.py's default)
  sift-magsac   SIFT + MAGSAC++ (a more robust, threshold-free RANSAC)
  sift+ecc      SIFT homography refined by ECC (dense photometric alignment,
                Evangelidis & Psarakis 2008), kept only if it improves the
                normalised correlation on the overlap
If a method finds no homography (too few matches) it falls back to identity
and the pair counts as a failure.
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

from stitch import blend_multiband, detect, feather_weight, match

DATA = HERE / "data" / "udis" / "testing"


def homography(a, b, method):
    """H mapping image b into image a, or None."""
    feat = "orb" if method == "orb" else "sift"
    fa, fb = detect(a, feat, 4000), detect(b, feat, 4000)
    m = match(fa, fb, feat, 0.75)
    if len(m) < 8:
        return None
    flag = cv2.USAC_MAGSAC if method == "sift-magsac" else cv2.RANSAC
    H, mask = cv2.findHomography(fb.kps[m[:, 1]], fa.kps[m[:, 0]], flag, 4.0, maxIters=5000, confidence=0.999)
    if H is None or mask.sum() < 8:
        return None
    return H


def overlap_scores(a, b, H):
    """PSNR and SSIM of image a vs warped image b, on their overlap."""
    h, w = a.shape[:2]
    wb = cv2.warpPerspective(b, H, (w, h), flags=cv2.INTER_LINEAR)
    m = cv2.warpPerspective(np.full(b.shape[:2], 255, np.uint8), H, (w, h), flags=cv2.INTER_NEAREST)
    m = cv2.erode(m, np.ones((3, 3), np.uint8)) > 0
    if m.sum() < 0.05 * h * w:
        return None
    A, B = a.astype(np.float64), wb.astype(np.float64)
    mse = ((A - B) ** 2)[m].mean()
    psnr = 10 * np.log10(255 ** 2 / max(mse, 1e-10))
    ssim = _ssim_masked(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), cv2.cvtColor(wb, cv2.COLOR_BGR2GRAY), m)
    return float(psnr), float(ssim), float(m.mean())


def _ssim_masked(x, y, m):
    x, y = x.astype(np.float64), y.astype(np.float64)
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    blur = lambda z: cv2.GaussianBlur(z, (11, 11), 1.5)
    mx, my = blur(x), blur(y)
    vx, vy, cxy = blur(x * x) - mx ** 2, blur(y * y) - my ** 2, blur(x * y) - mx * my
    s = ((2 * mx * my + C1) * (2 * cxy + C2)) / ((mx ** 2 + my ** 2 + C1) * (vx + vy + C2))
    m = cv2.erode(m.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0     # whole window inside the overlap
    return s[m].mean() if m.any() else s.mean()


def ecc_refine(a, b, H, iters=60):
    """Refine H (b -> a) by maximising the ECC criterion on grey, half-size images."""
    s = 0.5
    S = np.diag([s, s, 1.0])
    ga = cv2.GaussianBlur(cv2.cvtColor(cv2.resize(a, None, fx=s, fy=s), cv2.COLOR_BGR2GRAY), (5, 5), 1)
    gb = cv2.GaussianBlur(cv2.cvtColor(cv2.resize(b, None, fx=s, fy=s), cv2.COLOR_BGR2GRAY), (5, 5), 1)
    Hs = S @ H @ np.linalg.inv(S)
    # findTransformECC estimates the warp from template (a) coords to input (b) coords
    W = np.linalg.inv(Hs).astype(np.float32)
    W /= W[2, 2]
    try:
        cc, W = cv2.findTransformECC(ga, gb, W, cv2.MOTION_HOMOGRAPHY,
                                     (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iters, 1e-5), None, 3)
    except cv2.error:
        return H, False
    Hn = np.linalg.inv(S) @ np.linalg.inv(W.astype(np.float64)) @ S
    return Hn / Hn[2, 2], True


def ncc_overlap(a, b, H):
    h, w = a.shape[:2]
    ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float64)
    wb = cv2.warpPerspective(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), H, (w, h)).astype(np.float64)
    m = cv2.warpPerspective(np.full(b.shape[:2], 255, np.uint8), H, (w, h)) > 0
    if m.sum() < 100:
        return -1
    x, y = ga[m] - ga[m].mean(), wb[m] - wb[m].mean()
    return float((x * y).sum() / (np.sqrt((x * x).sum() * (y * y).sum()) + 1e-9))


def stitch_pair(a, b, H):
    """Two-image panorama, multi-band blended (for the figures)."""
    h, w = a.shape[:2]
    c = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32).reshape(-1, 1, 2)
    allc = np.vstack([c, cv2.perspectiveTransform(c, H)]).reshape(-1, 2)
    x0, y0 = np.floor(allc.min(0)).astype(int)
    x1, y1 = np.ceil(allc.max(0)).astype(int)
    if (x1 - x0) * (y1 - y0) > 6 * h * w:
        return None
    T = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], np.float64)
    size = (x1 - x0, y1 - y0)
    warped = [cv2.warpPerspective(a, T, size), cv2.warpPerspective(b, T @ H, size)]
    weights = [cv2.warpPerspective(feather_weight(h, w), T, size), cv2.warpPerspective(feather_weight(*b.shape[:2]), T @ H, size)]
    return blend_multiband(warped, weights)


METHODS = ["identity", "orb", "sift", "sift-magsac", "sift+ecc"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("-o", "--out", default=str(HERE / "outputs" / "udis"))
    ap.add_argument("--n", type=int, default=0, help="first n pairs only")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pairs = sorted(p for p in Path(a.data).iterdir() if (p / "1.jpg").exists())
    if a.n:
        pairs = pairs[:a.n]
    rows = []
    for k, p in enumerate(pairs):
        A, B = cv2.imread(str(p / "0.jpg")), cv2.imread(str(p / "1.jpg"))
        r = {"pair": p.name}
        Hs = {"identity": np.eye(3)}
        for m in ("orb", "sift", "sift-magsac"):
            t0 = time.time()
            Hs[m] = homography(A, B, m)
            r[f"{m}_sec"] = time.time() - t0
        t0 = time.time()
        if Hs["sift"] is not None:
            He, ok = ecc_refine(A, B, Hs["sift"])
            Hs["sift+ecc"] = He if ok and ncc_overlap(A, B, He) > ncc_overlap(A, B, Hs["sift"]) else Hs["sift"]
        else:
            Hs["sift+ecc"] = None
        r["sift+ecc_sec"] = r["sift_sec"] + time.time() - t0
        for m in METHODS:
            H = Hs[m]
            sc = overlap_scores(A, B, H) if H is not None else None
            if sc is None:                      # no homography, or an absurd one: count as failure
                sc = overlap_scores(A, B, np.eye(3))
                r[f"{m}_fail"] = 1
            else:
                r[f"{m}_fail"] = 0
            r[f"{m}_psnr"], r[f"{m}_ssim"], r[f"{m}_overlap"] = sc
        rows.append(r)
        if k % 100 == 0:
            print(f"{k}/{len(pairs)}  sift {np.mean([x['sift_psnr'] for x in rows]):.2f} dB  "
                  f"ecc {np.mean([x['sift+ecc_psnr'] for x in rows]):.2f} dB", flush=True)
        if p.name in ("00002", "00100", "00500", "01000"):
            pano = stitch_pair(A, B, Hs["sift+ecc"]) if Hs["sift+ecc"] is not None else None
            if pano is not None:
                s = 480 / pano.shape[0]
                ins = np.vstack([cv2.resize(A, (240, 240)), cv2.resize(B, (240, 240))])
                cv2.imwrite(str(out / f"pano_{p.name}.jpg"), np.hstack([ins, cv2.resize(pano, None, fx=s, fy=s)]),
                            [cv2.IMWRITE_JPEG_QUALITY, 88])
    json.dump(rows, open(out / "per_pair.json", "w"))
    # difficulty thirds by the identity PSNR (low = frames differ most)
    idp = np.array([r["identity_psnr"] for r in rows])
    q1, q2 = np.quantile(idp, [1 / 3, 2 / 3])
    level = np.where(idp >= q2, "easy", np.where(idp >= q1, "moderate", "hard"))
    res = {"pairs": len(rows), "methods": {}}
    for m in METHODS:
        P = np.array([r[f"{m}_psnr"] for r in rows])
        S = np.array([r[f"{m}_ssim"] for r in rows])
        d = {"psnr": {}, "ssim": {}}
        for lv in ("easy", "moderate", "hard"):
            d["psnr"][lv], d["ssim"][lv] = float(P[level == lv].mean()), float(S[level == lv].mean())
        d["psnr"]["all"], d["ssim"]["all"] = float(P.mean()), float(S.mean())
        d["failures"] = int(sum(r[f"{m}_fail"] for r in rows))
        d["sec_per_pair"] = float(np.mean([r[f"{m}_sec"] for r in rows])) if f"{m}_sec" in rows[0] else 0.0
        res["methods"][m] = d
    e, s_ = np.array([r["sift+ecc_psnr"] for r in rows]), np.array([r["sift_psnr"] for r in rows])
    res["ecc_improves_pairs"] = int((e > s_ + 0.05).sum())
    json.dump(res, open(out / "results.json", "w"), indent=1)
    md = [f"UDIS-D test set, {len(rows)} real pairs. PSNR (dB) / SSIM in the overlap after warping image 1 onto image 0.", "",
          "| method | easy | moderate | hard | all | no homography found | s / pair |", "|---|---|---|---|---|---|---|"]
    for m, d in res["methods"].items():
        cells = " | ".join(f"{d['psnr'][lv]:.2f} / {d['ssim'][lv]:.3f}" for lv in ("easy", "moderate", "hard", "all"))
        md.append(f"| {m} | {cells} | {d['failures']} | {d['sec_per_pair']:.2f} |")
    md += ["", f"ECC refinement improved {res['ecc_improves_pairs']} of {len(rows)} pairs by more than 0.05 dB."]
    (out / "results.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    # figure: PSNR distribution
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    for m in METHODS:
        ax.hist([r[f"{m}_psnr"] for r in rows], bins=np.arange(10, 36, 0.5), histtype="step", lw=1.4, label=m)
    ax.set_xlabel("overlap PSNR (dB)")
    ax.set_ylabel("pairs")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "psnr_hist.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
