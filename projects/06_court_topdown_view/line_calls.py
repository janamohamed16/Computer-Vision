"""In / out line calls from the court geometry ("electronic line judge").

    python line_calls.py -o outputs/line_calls        # needs data/tennis (get_data.py)

Once the court is registered (tennis.py: image -> court homography), a ball
bounce seen at image point p is at court point H^-1(p), and "in or out" is a
comparison with the court lines in metres. How good are such calls with our
registration?

The TennisCourtDetector frames have exact court keypoints but no labelled
bounces, so the test is built from the real frames' geometry:

  * the TRUE homography of each frame comes from its 14 annotated keypoints;
  * bounce points are placed on the court near the lines a singles rally is
    judged on (side lines, baselines; service lines for serves), at a known
    signed distance from the line: 1, 2, 5, 10, 20 and 50 cm, inside or out;
  * each bounce is projected into the image with the TRUE homography (where
    the camera really sees it), optionally moved by ball-detection noise
    (2 px), and mapped back to the court with OUR homography from tennis.py;
  * the call (in if the estimated point is inside the line) is compared with
    the truth. A frame where the court is not found gives no call (counted
    as wrong).

This isolates the error that court registration adds to a line call; a real
system also needs the bounce frame and the ball centre (TrackNet-style
detection), which this project does not do.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # this folder, for cvcommon/

import cv2
import numpy as np

from tennis import KP_M, L_C, S, SV, W_D, fit

HERE = Path(__file__).resolve().parent
DIST_CM = [1, 2, 5, 10, 20, 50]
# judged lines: (name, axis, value, inside direction, extent along the line)
LINES = [("side line (singles)", 0, S, +1, (0, L_C)), ("side line (singles)", 0, W_D - S, -1, (0, L_C)),
         ("baseline", 1, 0.0, +1, (S, W_D - S)), ("baseline", 1, L_C, -1, (S, W_D - S)),
         ("service line", 1, SV, +1, (S, W_D - S)), ("service line", 1, L_C - SV, -1, (S, W_D - S))]


def homographies(data: Path, cache: Path) -> list[dict]:
    if cache.exists():
        return json.load(open(cache))
    items = json.load(open(data / "val_400.json"))
    out = []
    for k, it in enumerate(items):
        img = cv2.imread(str(data / "images" / f"{it['id']}.png"))
        H, _ = fit(img)
        Hgt, _ = cv2.findHomography(KP_M, np.array(it["kps"], np.float64))
        out.append({"id": it["id"], "H": None if H is None else H.tolist(), "Hgt": Hgt.tolist()})
        if k % 50 == 0:
            print(f"  registered {k}/{len(items)}", flush=True)
    json.dump(out, open(cache, "w"))
    return out


def bounces(rng, n_per: int = 6):
    """Court points (x, y), signed distance d (m, + = in), line name, half (near/far)."""
    pts = []
    for name, ax, v, inside, (a, b) in LINES:
        for d_cm in DIST_CM:
            for sign in (+1, -1):
                for _ in range(n_per):
                    t = rng.uniform(a + 0.3, b - 0.3)
                    off = sign * d_cm / 100 * inside
                    p = (v + off, t) if ax == 0 else (t, v + off)
                    half = "far" if p[1] < L_C / 2 else "near"
                    pts.append((p[0], p[1], sign * d_cm, name, half))
    return pts


def is_in(x, y, name) -> bool:
    """In for the judged line: singles court for side lines / baselines,
    service box depth for service lines (the serve must land before it)."""
    if name == "service line":
        return S <= x <= W_D - S and SV <= y <= L_C - SV
    return S <= x <= W_D - S and 0 <= y <= L_C


def run(hs, rng, noise_px: float):
    rows = []
    P = bounces(np.random.default_rng(0))
    for h in hs:
        Hgt = np.array(h["Hgt"])
        H = None if h["H"] is None else np.array(h["H"])
        court = np.array([[p[0], p[1]] for p in P], np.float64).reshape(-1, 1, 2)
        img_pts = cv2.perspectiveTransform(court, Hgt).reshape(-1, 2)
        img_pts += rng.normal(0, noise_px, img_pts.shape) if noise_px else 0
        est = None if H is None else cv2.perspectiveTransform(img_pts.reshape(-1, 1, 2), np.linalg.inv(H)).reshape(-1, 2)
        for k, (x, y, d, name, half) in enumerate(P):
            truth = d > 0
            if est is None:
                rows.append((d, name, half, truth, None, np.nan))
                continue
            ex, ey = est[k]
            err = float(np.hypot(ex - x, ey - y))
            rows.append((d, name, half, truth, is_in(ex, ey, name), err))
    return rows


def summarise(rows):
    res = {}
    for d in DIST_CM:
        rs = [r for r in rows if abs(r[0]) == d]
        res[f"{d} cm"] = float(np.mean([r[4] == r[3] for r in rs]))
    for half in ("near", "far"):
        rs = [r for r in rows if r[2] == half and abs(r[0]) == 10]
        res[f"10 cm, {half} half"] = float(np.mean([r[4] == r[3] for r in rs]))
    errs = np.array([r[5] for r in rows if abs(r[0]) == 1])
    ok = errs[~np.isnan(errs)]
    res["position_error_cm_median"] = float(100 * np.median(ok))
    res["position_error_cm_p75"] = float(100 * np.percentile(ok, 75))
    return res


def per_frame_error(hs):
    """Median court-position error (cm) at the judged lines, per frame."""
    P = np.array([[p[0], p[1]] for p in bounces(np.random.default_rng(1), 2) if abs(p[2]) == 1], np.float64)
    out = []
    for h in hs:
        if h["H"] is None:
            out.append(np.inf)
            continue
        ip = cv2.perspectiveTransform(P.reshape(-1, 1, 2), np.array(h["Hgt"]))
        est = cv2.perspectiveTransform(ip, np.linalg.inv(np.array(h["H"]))).reshape(-1, 2)
        out.append(100 * float(np.median(np.hypot(*(est - P).T))))
    return np.array(out)


def cm_per_px(hs):
    """How many cm one image pixel covers at the far and near baselines (true geometry)."""
    far, near = [], []
    for h in hs:
        Hgt = np.array(h["Hgt"])
        for y, lst in ((0.0, far), (L_C, near)):
            p = cv2.perspectiveTransform(np.array([[[W_D / 2, y]], [[W_D / 2, y + 0.1]], [[W_D / 2 + 0.1, y]]]), Hgt).reshape(-1, 2)
            px_per_10cm = min(np.linalg.norm(p[1] - p[0]), np.linalg.norm(p[2] - p[0]))
            lst.append(10 / max(px_per_10cm, 1e-6))
    return float(np.median(far)), float(np.median(near))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(HERE / "data" / "tennis"))
    ap.add_argument("-o", "--out", default=str(HERE / "outputs" / "line_calls"))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    hs = homographies(Path(a.data), out / "homographies.json")
    rng = np.random.default_rng(0)
    res = {"frames": len(hs), "court_found": int(sum(h["H"] is not None for h in hs))}
    fe = per_frame_error(hs)
    good = fe < 50                                       # frames registered to within 50 cm at the lines
    res["frames_registered_within_10cm"] = float((fe < 10).mean())
    res["frames_registered_within_50cm"] = float(good.mean())
    res["cm_per_px_far_baseline"], res["cm_per_px_near_baseline"] = cm_per_px(hs)
    for noise in (0.0, 2.0):
        res[f"all frames, ball noise {noise:g}px"] = summarise(run(hs, rng, noise))
        res[f"well-registered frames, ball noise {noise:g}px"] = summarise(run([h for h, g in zip(hs, good) if g], rng, noise))
    json.dump(res, open(out / "line_calls.json", "w"), indent=1)
    keys = [f"{d} cm" for d in DIST_CM]
    md = ["| frames | ball-position noise | " + " | ".join(f"call correct at {k}" for k in keys) + " | court-position error at the lines (median) |",
          "|---|---|" + "---|" * (len(keys) + 1)]
    for name in ("all frames", "well-registered frames"):
        for noise in (0.0, 2.0):
            r = res[f"{name}, ball noise {noise:g}px"]
            n = len(hs) if name == "all frames" else int(good.sum())
            md.append(f"| {name} ({n}) | {noise:g} px | " + " | ".join(f"{r[k]:.0%}" for k in keys) +
                      f" | {r['position_error_cm_median']:.1f} cm |")
    (out / "line_calls.md").write_text("\n".join(md) + "\n")
    print(json.dumps(res, indent=1))
    print("\n".join(md))
    figure(hs, fe, out, Path(a.data))


def figure(hs, fe, out: Path, data: Path):
    """One well-registered frame: true bounce marks (green in / red out) and our calls."""
    from tennis import overlay
    order = np.argsort(fe)
    h = hs[int(order[len(order) // 4])]                      # a typical good frame (25th percentile)
    img = cv2.imread(str(data / "images" / f"{h['id']}.png"))
    vis = overlay(img, np.array(h["H"]))
    rng = np.random.default_rng(3)
    P = [p for p in bounces(rng, 1) if abs(p[2]) in (5, 20)]
    court = np.array([[p[0], p[1]] for p in P]).reshape(-1, 1, 2)
    ip = cv2.perspectiveTransform(court, np.array(h["Hgt"])).reshape(-1, 2)
    est = cv2.perspectiveTransform(ip.reshape(-1, 1, 2), np.linalg.inv(np.array(h["H"]))).reshape(-1, 2)
    wrong = 0
    for (x, y, d, name, half), q, e in zip(P, ip, est):
        call = is_in(e[0], e[1], name)
        col = (0, 200, 0) if call else (0, 0, 255)
        cv2.circle(vis, tuple(q.astype(int)), 4, col, -1)
        if call != (d > 0):
            wrong += 1
            cv2.circle(vis, tuple(q.astype(int)), 9, (0, 255, 255), 2)
    cv2.putText(vis, f"{h['id']}: court error at the lines {fe[order[len(order) // 4]]:.1f} cm; "
                     f"calls (green in / red out), {wrong} wrong of {len(P)} (yellow)",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(out / "line_calls_example.jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 85])
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3.2))
    f = np.where(np.isfinite(fe), fe, 1e4)
    ax.hist(np.clip(f, 0.1, 1000), bins=np.logspace(-1, 3, 41), color="#4C72B0")
    ax.set_xscale("log")
    ax.axvline(10, color="r", ls="--", lw=1)
    ax.set_xlabel("court-position error at the lines (cm, log scale)")
    ax.set_ylabel("frames")
    ax.set_title("400 broadcast frames: registration error on the court")
    fig.tight_layout()
    fig.savefig(out / "position_error_hist.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
