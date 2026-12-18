"""Tennis-court registration on real broadcast frames (template matching).

    python get_data.py                       # 400 test frames + keypoints -> data/tennis
    python tennis.py eval -o outputs/tennis  # keypoint accuracy, top-down views
    python tennis.py frame.png -o out/       # one image -> overlay + top-down view

Pipeline (classical, auditable):
  1. white-line mask: bright, unsaturated paint, brighter than its
     neighbourhood (court colour varies: hard, clay, grass)
  2. Hough transform for infinite lines; non-maximum suppression in
     (rho, theta); lines split into "across" (baselines / service lines,
     near horizontal) and "along" (side lines / centre line)
  3. template matching: every pair of across-lines x every pair of
     along-lines, each assigned to every possible line of the real court
     model (ITF dimensions), gives 4 intersections -> a homography. The
     court model is projected with it and scored by how much of it lands on
     white paint (minus how much lands on nothing). The best hypothesis wins.
  4. refinement: each model line is re-fitted to the paint pixels near its
     projection, and the homography is re-estimated from all 14 line
     intersections.
  5. top-down view: warp the frame onto the court diagram.

The 14 keypoints (TennisCourtDetector convention): 0-3 doubles corners
(far left, far right, near left, near right), 4-7 singles corners (far left,
near left, far right, near right), 8-11 service-line ends (far L, far R, near
L, near R), 12-13 centre service line ends (far, near).
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # this folder, for cvcommon/

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
W_D, L_C = 10.97, 23.77                    # doubles width, court length (m)
S = (10.97 - 8.23) / 2                     # singles inset
SV = 23.77 / 2 - 6.40                      # baseline -> service line
KP_M = np.array([[0, 0], [W_D, 0], [0, L_C], [W_D, L_C], [S, 0], [S, L_C], [W_D - S, 0], [W_D - S, L_C],
                 [S, SV], [W_D - S, SV], [S, L_C - SV], [W_D - S, L_C - SV], [W_D / 2, SV], [W_D / 2, L_C - SV]],
                np.float64)
ACROSS_Y = [0.0, SV, L_C - SV, L_C]        # model y of across-lines
ALONG_X = [0.0, S, W_D / 2, W_D - S, W_D]  # model x of along-lines
# model line segments ((x0, y0), (x1, y1))
SEGMENTS = [((0, 0), (W_D, 0)), ((0, L_C), (W_D, L_C)), ((S, SV), (W_D - S, SV)), ((S, L_C - SV), (W_D - S, L_C - SV)),
            ((0, 0), (0, L_C)), ((W_D, 0), (W_D, L_C)), ((S, 0), (S, L_C)), ((W_D - S, 0), (W_D - S, L_C)),
            ((W_D / 2, SV), (W_D / 2, L_C - SV))]


def model_points(step: float = 0.1) -> np.ndarray:
    pts = []
    for (x0, y0), (x1, y1) in SEGMENTS:
        n = max(2, int(np.hypot(x1 - x0, y1 - y0) / step))
        t = np.linspace(0, 1, n)[:, None]
        pts.append(np.array([x0, y0]) * (1 - t) + np.array([x1, y1]) * t)
    return np.concatenate(pts)


MODEL_PTS = model_points()


def court_region(img: np.ndarray) -> np.ndarray:
    """The playing surface: pixels of the dominant colour of the lower-centre
    of the frame (hard, clay or grass), largest blob, convex hull, dilated.
    Keeps the line search off the crowd, the boards and the scoreboard."""
    lab = cv2.cvtColor(cv2.GaussianBlur(img, (7, 7), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    h, w = lab.shape[:2]
    ref = np.median(lab[int(0.45 * h):int(0.8 * h), int(0.3 * w):int(0.7 * w)].reshape(-1, 3), 0)
    d = np.linalg.norm((lab - ref)[..., 1:], axis=2) + 0.3 * np.abs(lab[..., 0] - ref[0])
    m = (d < 22).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    n, lab_, st, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return np.full((h, w), 255, np.uint8)
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    cnts, _ = cv2.findContours((lab_ == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros((h, w), np.uint8)
    cv2.fillPoly(out, [cv2.convexHull(max(cnts, key=cv2.contourArea))], 255)
    return cv2.dilate(out, np.ones((25, 25), np.uint8))


NET_DENS = 0.35


def line_mask(img: np.ndarray, net_filter: bool = True) -> np.ndarray:
    """Court paint: low-saturation pixels clearly brighter than their surroundings.

    Lines are white (low saturation, high value) and thin, so a pixel must beat
    the local mean brightness; a 7x7 opening removes blobs wider than a line.
    Optionally, dense white texture (the net mesh, logos) is dropped by a
    local-density check. Everything off the playing surface is removed.
    """
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    v = hsv[..., 2].astype(np.int16)
    local = cv2.blur(hsv[..., 2], (21, 21)).astype(np.int16)
    m = ((hsv[..., 1] < 100) & (v > local + 15) & (v > 110)).astype(np.uint8) * 255
    m = cv2.subtract(m, cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8)))
    if net_filter:
        dens = cv2.blur((m > 0).astype(np.float32), (21, 21))
        m[dens > NET_DENS] = 0
    return cv2.bitwise_and(m, court_region(img))


def hough_lines(mask: np.ndarray, max_lines: int = 18):
    """Infinite lines (rho, theta) with NMS, strongest first."""
    lines = cv2.HoughLines(mask, 1, np.pi / 360, threshold=int(0.12 * mask.shape[1]))
    if lines is None:
        return []
    out = []
    for rho, th in lines[:, 0]:
        if rho < 0:
            rho, th = -rho, th - np.pi
        if all(abs(rho - r) > 12 or abs(np.angle(np.exp(1j * (th - t)))) > np.radians(3) for r, t in out):
            out.append((float(rho), float(th)))
        if len(out) >= max_lines:
            break
    return out


def intersect(l1, l2):
    (r1, t1), (r2, t2) = l1, l2
    A = np.array([[np.cos(t1), np.sin(t1)], [np.cos(t2), np.sin(t2)]])
    if abs(np.linalg.det(A)) < 1e-6:
        return None
    return np.linalg.solve(A, [r1, r2])


def score_h(H, dil: np.ndarray) -> float:
    p = cv2.perspectiveTransform(MODEL_PTS.reshape(-1, 1, 2), H).reshape(-1, 2)
    h, w = dil.shape
    inside = (p[:, 0] >= 0) & (p[:, 0] < w) & (p[:, 1] >= 0) & (p[:, 1] < h)
    if inside.mean() < 0.4:
        return -1e9
    # weight each model point by its spacing in the image, so the score
    # counts covered pixels of line, not model points (a tiny court laid on
    # some texture cannot beat the real one)
    step = np.r_[np.linalg.norm(np.diff(p, axis=0), axis=1), 0]
    step = np.minimum(step, 20)
    q = p[inside].astype(int)
    hit = dil[q[:, 1], q[:, 0]] > 0
    wgt = step[inside]
    return float((wgt * hit).sum() - 0.5 * (wgt * ~hit).sum())


def plausible(H, shape) -> bool:
    # every model point must be in front of the camera (no folded projections)
    hw = np.c_[MODEL_PTS[::25], np.ones(len(MODEL_PTS[::25]))] @ H.T
    if not ((hw[:, 2] > 0).all() or (hw[:, 2] < 0).all()):
        return False
    c = cv2.perspectiveTransform(KP_M[:4].reshape(-1, 1, 2), H).reshape(-1, 2)   # FL FR NL NR
    quad = np.array([c[0], c[1], c[3], c[2]], np.float32)
    if not cv2.isContourConvex(quad.reshape(-1, 1, 2)):
        return False
    a = cv2.contourArea(quad)
    if a < 0.03 * shape[0] * shape[1]:
        return False
    # far side above near side, left left of right (broadcast view)
    return c[0, 1] < c[2, 1] and c[1, 1] < c[3, 1] and c[0, 0] < c[1, 0] and c[2, 0] < c[3, 0]


def fit(img: np.ndarray):
    mask = line_mask(img)
    dil = cv2.dilate(mask, np.ones((5, 5), np.uint8))
    lines = hough_lines(mask)
    across = [l for l in lines if abs(np.degrees(l[1]) - 90) < 25 or abs(np.degrees(l[1]) + 90) < 25]
    along = [l for l in lines if l not in across]
    best, best_H = -1e9, None
    across.sort(key=lambda l: l[0] * np.sin(l[1]))   # by image y
    for (a1, a2) in itertools.combinations(across[:8], 2):
        # sort the pair by image y at the image centre
        ys = []
        for l in (a1, a2):
            r, t = l
            ys.append((r - img.shape[1] / 2 * np.cos(t)) / max(np.sin(t), 1e-6))
        a1, a2 = (a1, a2) if ys[0] < ys[1] else (a2, a1)
        for (b1, b2) in itertools.combinations(along[:8], 2):
            p = [intersect(a1, b1), intersect(a1, b2), intersect(a2, b1), intersect(a2, b2)]
            if any(q is None for q in p):
                continue
            p = np.array(p)
            if p[0, 0] > p[1, 0]:
                p = p[[1, 0, 3, 2]]
            for ya, yb in itertools.combinations(ACROSS_Y, 2):
                for xa, xb in itertools.combinations(ALONG_X, 2):
                    if xa == W_D / 2 or xb == W_D / 2:
                        if not (SV <= ya and yb <= L_C - SV):
                            continue
                    src = np.array([[xa, ya], [xb, ya], [xa, yb], [xb, yb]], np.float32)
                    H = cv2.getPerspectiveTransform(src, p.astype(np.float32))
                    if not plausible(H, img.shape):
                        continue
                    s = score_h(H, dil)
                    if s > best:
                        best, best_H = s, H
    if best_H is None:
        return None, mask
    Hr = refine(best_H, mask)
    if not plausible(Hr, img.shape) or score_h(Hr, dil) < best:
        Hr = best_H
    return Hr, mask


def refine(H, mask: np.ndarray, band: float = 6.0, iters: int = 2):
    """Re-fit each model line to nearby paint pixels, re-estimate H from intersections."""
    ys, xs = np.nonzero(mask)
    P = np.stack([xs, ys], 1).astype(np.float64)
    for _ in range(iters):
        fitted = {}
        for k, ((x0, y0), (x1, y1)) in enumerate(SEGMENTS):
            a, b = cv2.perspectiveTransform(np.array([[[x0, y0]], [[x1, y1]]], np.float64), H).reshape(2, 2)
            d = b - a
            L = np.linalg.norm(d)
            if L < 20:
                continue
            n = np.array([-d[1], d[0]]) / L
            t = (P - a) @ d / L ** 2
            dist = np.abs((P - a) @ n)
            sel = P[(dist < band) & (t > 0.05) & (t < 0.95)]
            if len(sel) < 0.3 * L:
                continue
            vx, vy, cx, cy = cv2.fitLine(sel.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
            th = np.arctan2(vx, -vy)             # normal angle
            fitted[k] = (cx * np.cos(th) + cy * np.sin(th), th)
        # intersections of fitted lines for the 14 keypoints
        pairs = {0: (0, 4), 1: (0, 5), 2: (1, 4), 3: (1, 5), 4: (0, 6), 5: (1, 6), 6: (0, 7), 7: (1, 7),
                 8: (2, 6), 9: (2, 7), 10: (3, 6), 11: (3, 7), 12: (2, 8), 13: (3, 8)}
        src, dst = [], []
        for kp, (i, j) in pairs.items():
            if i in fitted and j in fitted:
                q = intersect(fitted[i], fitted[j])
                if q is not None:
                    src.append(KP_M[kp]); dst.append(q)
        if len(src) < 6:
            break
        H2, _ = cv2.findHomography(np.array(src), np.array(dst), cv2.RANSAC, 4.0)
        if H2 is None:
            break
        H = H2
    return H


def keypoints(H) -> np.ndarray:
    return cv2.perspectiveTransform(KP_M.reshape(-1, 1, 2), H).reshape(-1, 2)


def topdown(img, H, ppm: int = 20, margin: float = 2.0):
    """Warp the frame onto a top-down court diagram (court length vertical)."""
    Wpx, Hpx = int((W_D + 2 * margin) * ppm), int((L_C + 2 * margin) * ppm)
    T = np.array([[ppm, 0, margin * ppm], [0, ppm, margin * ppm], [0, 0, 1]])   # metres -> diagram px
    warped = cv2.warpPerspective(img, T @ np.linalg.inv(H), (Wpx, Hpx))
    for (x0, y0), (x1, y1) in SEGMENTS:
        cv2.line(warped, (int((x0 + margin) * ppm), int((y0 + margin) * ppm)),
                 (int((x1 + margin) * ppm), int((y1 + margin) * ppm)), (0, 255, 255), 1, cv2.LINE_AA)
    return warped


def overlay(img, H, gt=None):
    out = img.copy()
    for (x0, y0), (x1, y1) in SEGMENTS:
        a, b = cv2.perspectiveTransform(np.array([[[x0, y0]], [[x1, y1]]], np.float64), H).reshape(2, 2)
        cv2.line(out, tuple(a.astype(int)), tuple(b.astype(int)), (0, 0, 255), 2, cv2.LINE_AA)
    if gt is not None:
        for x, y in gt:
            cv2.circle(out, (int(x), int(y)), 5, (0, 255, 0), -1)
    return out


def evaluate(a):
    data = Path(a.data)
    items = json.load(open(data / "val_400.json"))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    errs, fails, times, per = [], 0, [], []
    for k, it in enumerate(items):
        img = cv2.imread(str(data / "images" / f"{it['id']}.png"))
        gt = np.array(it["kps"], np.float64)
        t0 = time.time()
        H, _ = fit(img)
        times.append(time.time() - t0)
        if H is None:
            fails += 1
            per.append({"id": it["id"], "ok": False})
            continue
        e = np.linalg.norm(keypoints(H) - gt, axis=1)
        errs.append(e)
        per.append({"id": it["id"], "ok": True, "median_err": float(np.median(e)), "max_err": float(e.max())})
        if k % 50 == 0:
            print(f"  {k}/{len(items)}  median so far {np.median(np.concatenate(errs)) if errs else 0:.1f}px", flush=True)
    E = np.stack(errs)                                       # (n_ok, 14)
    med = np.median(E, 1)
    n = len(items)
    res = {"frames": n, "no_court_found": fails,
           "keypoint_err_px": {"median": float(np.median(E)), "mean": float(E.mean()), "p90": float(np.percentile(E, 90))},
           "frames_all_kps_within_5px": float((E.max(1) <= 5).sum() / n),
           "frames_median_within_5px": float((med <= 5).sum() / n),
           "frames_median_within_10px": float((med <= 10).sum() / n),
           "frames_gross_failure_median_over_50px": float((med > 50).sum() / n),
           "per_keypoint_median_px": [float(x) for x in np.median(E, 0)],
           "seconds_per_frame": float(np.mean(times))}
    json.dump({"summary": res, "per_frame": per}, open(out / "results.json", "w"), indent=1)
    md = [f"Tennis-court registration on {n} real broadcast frames (TennisCourtDetector validation split).", "",
          "| measure | value |", "|---|---|",
          f"| court found | {(n - fails) / n:.1%} |",
          f"| keypoint error, median / mean / 90th pct | {res['keypoint_err_px']['median']:.1f} / {res['keypoint_err_px']['mean']:.1f} / {res['keypoint_err_px']['p90']:.1f} px |",
          f"| frames with median keypoint error <= 5 px | {res['frames_median_within_5px']:.1%} |",
          f"| frames with median keypoint error <= 10 px | {res['frames_median_within_10px']:.1%} |",
          f"| frames with all 14 keypoints <= 5 px | {res['frames_all_kps_within_5px']:.1%} |",
          f"| gross failures (median error > 50 px) | {res['frames_gross_failure_median_over_50px']:.1%} |",
          f"| time per 1280x720 frame | {res['seconds_per_frame']:.2f} s |"]
    (out / "results.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    figures(a)


def figures(a):
    """Successes (one per court colour where possible) and the worst failures."""
    data, out = Path(a.data), Path(a.out)
    items = {i["id"]: i for i in json.load(open(data / "val_400.json"))}
    per = json.load(open(out / "results.json"))["per_frame"]
    for f in out.glob("example_*.jpg"):
        f.unlink()
    for f in out.glob("failure_*.jpg"):
        f.unlink()
    good = [p for p in per if p["ok"] and p["median_err"] <= 3]
    bad = sorted([p for p in per if p["ok"]], key=lambda p: -p["median_err"])

    def surface(img):                     # mean hue of the court centre
        h = cv2.cvtColor(img[300:500, 400:880], cv2.COLOR_BGR2HSV)[..., 0]
        return "clay" if np.median(h) < 20 else "grass" if np.median(h) < 60 else "hard"
    seen, chosen = set(), []
    for p in good:
        img = cv2.imread(str(data / "images" / f"{p['id']}.png"))
        s_ = surface(img)
        if s_ not in seen or (len(chosen) < 3 and len(seen) == 3):
            seen.add(s_)
            chosen.append((p, img, s_))
        if len(chosen) == 3:
            break
    for j, (p, img, s_) in enumerate(chosen):
        H, _ = fit(img)
        gt = np.array(items[p["id"]]["kps"])
        ov = overlay(img, H, gt)
        td = topdown(img, H)
        td = cv2.resize(td, (int(td.shape[1] * 720 / td.shape[0]), 720))
        cv2.imwrite(str(out / f"example_{j}_{s_}.jpg"), cv2.resize(np.hstack([ov, td]), None, fx=0.6, fy=0.6),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
    for j, p in enumerate(bad[:2]):
        img = cv2.imread(str(data / "images" / f"{p['id']}.png"))
        H, m = fit(img)
        gt = np.array(items[p["id"]]["kps"])
        cv2.imwrite(str(out / f"failure_{j}.jpg"),
                    cv2.resize(np.hstack([overlay(img, H, gt), cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)]), None, fx=0.5, fy=0.5),
                    [cv2.IMWRITE_JPEG_QUALITY, 80])
    # error distribution
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    med = np.array([p["median_err"] for p in per if p["ok"]])
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.hist(np.clip(med, 0, 60), bins=np.arange(0, 61, 1))
    ax.set_xlabel("median keypoint error per frame (px, clipped at 60)")
    ax.set_ylabel("frames")
    ax.set_title(f"{len(per)} test frames: {np.mean(med <= 5):.0%} within 5 px", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "error_hist.png", dpi=130)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="'eval' or an image path")
    ap.add_argument("--data", default=str(HERE / "data" / "tennis"))
    ap.add_argument("-o", "--out", default=str(HERE / "outputs" / "tennis"))
    a = ap.parse_args(argv)
    if a.input == "eval":
        return evaluate(a)
    if a.input == "figures":
        return figures(a)
    img = cv2.imread(a.input)
    H, _ = fit(img)
    if H is None:
        raise SystemExit("no court found")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "overlay.jpg"), overlay(img, H))
    cv2.imwrite(str(out / "topdown.jpg"), topdown(img, H))
    print(json.dumps({"keypoints": keypoints(H).round(1).tolist()}))


if __name__ == "__main__":
    main()
