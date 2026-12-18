"""How accurately are fiducial markers located? AprilTag benchmark (ICRA 2020).

    python get_data.py                           # forward + circle scenarios -> data/apriltag
    python apriltag_eval.py -o outputs/apriltag

Data: Kallwies, Forkel & Wuensche, "Determining and Improving the Localization
Accuracy of AprilTag Detection", ICRA 2020. A board of 154 AprilTags (36h11,
13 cm) rendered with an exact pinhole camera (f = 1130 px, 2448 x 2048), with
the true image position of every tag corner:
  forward   50 frames, camera drives from 18 m to 2 m towards the board
  circle   181 frames, camera circles the board at 3 m, viewing angle -90..90 deg
Rendered data is used because a real photo never has exact ground truth for
sub-pixel corner positions; the paper uses it for the same reason.

Detectors compared (all on the same frames):
  opencv-none      OpenCV ArUco, DICT_APRILTAG_36h11, no corner refinement
  opencv-subpix    + cornerSubPix (corner = saddle of image gradients)
  opencv-contour   + line fit to the contour of each side
  opencv-apriltag  + OpenCV's port of AprilTag's quad fitting
  apriltag3        the original AprilTag 3 C library (pupil-apriltags), refine_edges

Measures: detection rate of fully visible tags; corner error (px) against the
true corners; and what matters for AR, the 6-DoF pose error: the pose from the
detected corners (solvePnP, IPPE_SQUARE) against the pose from the true corners,
as translation error (mm and % of distance) and rotation error (deg).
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

F_PX, W, H = 1130.0, 2448, 2048
TAG_M = 0.13
K = np.array([[F_PX, 0, (W - 1) / 2], [0, F_PX, (H - 1) / 2], [0, 0, 1]])   # pixel centres at integers
OBJ = np.array([[-1, 1, 0], [1, 1, 0], [1, -1, 0], [-1, -1, 0]], np.float64) * TAG_M / 2   # IPPE_SQUARE order
OPENCV_SHIFT = 0.5
IPPE_ORDER = [3, 2, 1, 0]      # dataset corner order (BL, BR, TR, TL in the image) -> TL, TR, BR, BL


def make_detectors():
    dets = {}
    D = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    for name, m in (("opencv-none", cv2.aruco.CORNER_REFINE_NONE), ("opencv-subpix", cv2.aruco.CORNER_REFINE_SUBPIX),
                    ("opencv-contour", cv2.aruco.CORNER_REFINE_CONTOUR),
                    ("opencv-apriltag", cv2.aruco.CORNER_REFINE_APRILTAG)):
        p = cv2.aruco.DetectorParameters()
        p.cornerRefinementMethod = m
        det = cv2.aruco.ArucoDetector(D, p)

        shift = 0.0 if m == cv2.aruco.CORNER_REFINE_APRILTAG else 1.0   # times OPENCV_SHIFT

        def run(g, det=det, shift=shift):
            c, ids, _ = det.detectMarkers(g)
            # OpenCV's ArUco corners (except with the AprilTag refinement) come out
            # 0.5 px up-left of the convention used by AprilTag and by the ground
            # truth (pixel centres at integer coordinates); measured on this data:
            # mean offset (-0.495, -0.49) px. Shifted back here so the comparison
            # is about accuracy, not about conventions.
            return {} if ids is None else {int(i): cc.reshape(4, 2).astype(np.float64) + shift * OPENCV_SHIFT
                                           for i, cc in zip(ids.ravel(), c)}
        dets[name] = run
    try:
        import pupil_apriltags
        at = pupil_apriltags.Detector(families="tag36h11", quad_decimate=1.0, refine_edges=1, nthreads=1)
        dets["apriltag3"] = lambda g: {int(r.tag_id): np.asarray(r.corners, np.float64) for r in at.detect(g)}
    except ImportError:
        print("pupil-apriltags not installed: skipping the AprilTag 3 library")
    return dets


def match_corners(det, gt):
    """Reorder detected corners to the dataset's order (nearest true corner)."""
    d = np.linalg.norm(det[:, None] - gt[None], axis=2)
    best = min(range(8), key=lambda k: sum(d[(np.arange(4) * (1 if k < 4 else -1) + k) % 4, np.arange(4)]))
    order = (np.arange(4) * (1 if best < 4 else -1) + best) % 4
    return det[order]


def pose(c):
    try:
        ok, r, t = cv2.solvePnP(OBJ, c[IPPE_ORDER].astype(np.float64), K, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    except cv2.error:
        return None
    if not ok or r is None or np.size(r) != 3:      # degenerate (tag seen edge-on)
        return None
    return cv2.Rodrigues(r)[0], t.ravel()


def evaluate_scenario(root: Path, scen: str, dets, step: int, log=print):
    import pandas as pd
    g = pd.read_csv(root / scen / "tags.csv")
    g = g[g.tag_fully_visible == 1]
    images = sorted(g.image.unique())
    rows = []
    for fi, im in enumerate(images[::step]):
        idx = images.index(im)
        gray = cv2.imread(str(root / scen / "pure_tags_images" / im), cv2.IMREAD_GRAYSCALE)
        gi = g[g.image == im].sort_values(["tag_id", "corner"])
        gts = {int(t): s[["ground_truth_x", "ground_truth_y"]].to_numpy(np.float64) for t, s in gi.groupby("tag_id")}
        gpose = {t: pose(c) for t, c in gts.items()}
        gts = {t: c for t, c in gts.items() if gpose[t] is not None}
        for name, fn in dets.items():
            t0 = time.time()
            found = fn(gray)
            dt = time.time() - t0
            for t, gc in gts.items():
                side = float(np.mean(np.linalg.norm(gc - np.roll(gc, 1, 0), axis=1)))
                r = {"scenario": scen, "frame": idx, "detector": name, "tag": t, "side_px": side, "sec": dt}
                if t in found:
                    dc = match_corners(found[t], gc)
                    e = np.linalg.norm(dc - gc, axis=1)
                    R0, t0_ = gpose[t]
                    r.update(found=1, corner_err=float(e.mean()), dist_m=float(np.linalg.norm(t0_)))
                    p1 = pose(dc)
                    if p1 is not None:
                        R1, t1 = p1
                        ang = np.degrees(np.arccos(np.clip((np.trace(R1 @ R0.T) - 1) / 2, -1, 1)))
                        r.update(t_err_mm=float(1000 * np.linalg.norm(t1 - t0_)), rot_err_deg=float(ang))
                else:
                    r.update(found=0, dist_m=float(np.linalg.norm(gpose[t][1])))
                rows.append(r)
        if fi % 10 == 0:
            log(f"  {scen} {fi + 1}/{len(images[::step])}")
    return rows


def summarise(df):
    out = {}
    for (scen, det), s in df.groupby(["scenario", "detector"]):
        f = s[s.found == 1]
        out.setdefault(scen, {})[det] = {
            "detection_rate": float(s.found.mean()),
            "corner_err_px_mean": float(f.corner_err.mean()), "corner_err_px_median": float(f.corner_err.median()),
            "corner_err_px_p95": float(f.corner_err.quantile(0.95)),
            "t_err_mm_median": float(f.t_err_mm.median()),
            "t_err_pct_of_distance_median": float((100 * f.t_err_mm / 1000 / f.dist_m).median()),
            "rot_err_deg_median": float(f.rot_err_deg.median()),
            "rot_err_deg_p95": float(f.rot_err_deg.quantile(0.95)),
            "sec_per_frame": float(s.groupby("frame").sec.first().mean())}
    return out


def common_subset(df):
    """Only tag views that EVERY detector found, so accuracy is compared on the same tags."""
    key = ["scenario", "frame", "tag"]
    n_det = df.detector.nunique()
    ok = df[df.found == 1].groupby(key).detector.nunique()
    ok = ok[ok == n_det].reset_index()[key]
    return df.merge(ok, on=key)


def plots(df, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    dets = list(dict.fromkeys(df.detector))
    fw = df[df.scenario == "forward"]
    if len(fw):
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
        bins = np.array([4, 6, 8, 10, 12, 16, 20, 30, 45, 70, 110])
        mid = np.sqrt(bins[1:] * bins[:-1])
        for d in dets:
            s = fw[fw.detector == d]
            k = np.digitize(s.side_px, bins) - 1
            rate = [s.found[k == i].mean() if (k == i).any() else np.nan for i in range(len(mid))]
            err = [s.corner_err[(k == i) & (s.found == 1)].median() if ((k == i) & (s.found == 1)).any() else np.nan
                   for i in range(len(mid))]
            ax[0].plot(mid, rate, "o-", label=d, ms=3)
            ax[1].plot(mid, err, "o-", label=d, ms=3)
        for a_ in ax:
            a_.set_xscale("log")
            a_.set_xlabel("tag side in the image (px)")
            a_.grid(alpha=0.3)
        ax[0].set_ylabel("detection rate")
        ax[1].set_ylabel("median corner error (px)")
        ax[1].set_yscale("log")
        ax[0].legend(fontsize=7)
        fig.suptitle("forward: camera from 18 m to 2 m", fontsize=10)
        fig.tight_layout()
        fig.savefig(out / "forward_vs_size.png", dpi=130)
        plt.close(fig)
    ci = df[df.scenario == "circle"]
    if len(ci):
        nf = ci.frame.max() + 1
        fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
        for d in dets:
            s = ci[ci.detector == d].copy()
            s["angle"] = -90 + 180 * s.frame / (nf - 1)
            gb = s.groupby("angle")
            ax[0].plot(gb.found.mean(), label=d, lw=1)
            f = s[s.found == 1].groupby("angle")
            ax[1].plot(f.corner_err.median(), lw=1)
            ax[2].plot(f.rot_err_deg.median(), lw=1)
        ax[0].set_ylabel("detection rate")
        ax[1].set_ylabel("median corner error (px)")
        ax[2].set_ylabel("median rotation error (deg)")
        ax[2].set_yscale("log")
        for a_ in ax:
            a_.set_xlabel("viewing angle (deg)")
            a_.grid(alpha=0.3)
        ax[0].legend(fontsize=7)
        fig.suptitle("circle: camera at 3 m, viewing angle -90..90 deg", fontsize=10)
        fig.tight_layout()
        fig.savefig(out / "circle_vs_angle.png", dpi=130)
        plt.close(fig)


def example(root, out, dets):
    """Crop of a distant, slanted tag with true vs detected corners."""
    import pandas as pd
    g = pd.read_csv(root / "circle" / "tags.csv")
    im = sorted(g.image.unique())[140]           # 50 deg
    gray = cv2.imread(str(root / "circle" / "pure_tags_images" / im), cv2.IMREAD_GRAYSCALE)
    gi = g[(g.image == im) & (g.tag_fully_visible == 1)]
    names = [n for n in ("opencv-none", "opencv-subpix", "apriltag3") if n in dets]
    found = {n: dets[n](gray) for n in names}
    ids = sorted(set(gi.tag_id), key=lambda t: abs(t - 77))        # near the board centre
    t = next((int(t) for t in ids if all(t in f for f in found.values())), int(ids[0]))
    gc = gi[gi.tag_id == t].sort_values("corner")[["ground_truth_x", "ground_truth_y"]].to_numpy()
    x0, y0 = (gc.min(0) - 12).astype(int)
    x1, y1 = (gc.max(0) + 12).astype(int)
    S = 8
    tiles = []
    for name in names:
        crop = cv2.resize(cv2.cvtColor(gray[y0:y1, x0:x1], cv2.COLOR_GRAY2BGR), None, fx=S, fy=S,
                          interpolation=cv2.INTER_NEAREST)
        f = found[name]
        for p in gc:
            cv2.circle(crop, tuple(((p - [x0, y0] + 0.5) * S).astype(int)), 7, (0, 200, 0), 2)
        if t in f:
            for p in f[t]:
                cv2.drawMarker(crop, tuple(((p - [x0, y0] + 0.5) * S).astype(int)), (0, 0, 255), cv2.MARKER_CROSS, 14, 2)
        if t in f:
            e = np.linalg.norm(match_corners(f[t], gc) - gc, axis=1).mean()
            name = f"{name}: {e:.2f} px"
        cv2.putText(crop, name, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        tiles.append(crop)
    hmax = max(t_.shape[0] for t_ in tiles)
    tiles = [cv2.copyMakeBorder(t_, 0, hmax - t_.shape[0], 0, 6, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for t_ in tiles]
    cv2.imwrite(str(out / "example_corners.png"), np.hstack(tiles))


def main(argv=None):
    import pandas as pd
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(HERE / "data" / "apriltag"))
    ap.add_argument("-o", "--out", default=str(HERE / "outputs" / "apriltag"))
    ap.add_argument("--circle-step", type=int, default=2, help="use every n-th circle frame")
    ap.add_argument("--report-only", action="store_true", help="re-make tables / figures from per_tag.csv.gz")
    ap.add_argument("--no-shift", action="store_true", help="keep OpenCV's raw corner convention")
    a = ap.parse_args(argv)
    global OPENCV_SHIFT
    if a.no_shift:
        OPENCV_SHIFT = 0.0
    root, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dets = make_detectors()
    rows = [] if a.report_only else (evaluate_scenario(root, "forward", dets, 1)
                                     + evaluate_scenario(root, "circle", dets, a.circle_step))
    if a.report_only:
        df = pd.read_csv(out / "per_tag.csv.gz")
    else:
        df = pd.DataFrame(rows)
        df.to_csv(out / "per_tag.csv.gz", index=False, compression="gzip")
    res = summarise(df)
    common = summarise(common_subset(df))
    res = {"all_tags": res, "tags_found_by_every_detector": common}
    json.dump(res, open(out / "results.json", "w"), indent=1)
    plots(df, out)
    example(root, out, dets)
    md = []
    for scen, r in res["all_tags"].items():
        md += [f"**{scen}** ({df[df.scenario == scen].frame.nunique()} frames, "
               f"{len(df[(df.scenario == scen) & (df.detector == next(iter(dets)))])} tag views)", "",
               "| detector | detected | corner err. mean / median / p95 (px) | position err. median | rotation err. median / p95 | s / frame |",
               "|---|---|---|---|---|---|"]
        for d, v in r.items():
            md.append(f"| {d} | {v['detection_rate']:.1%} | {v['corner_err_px_mean']:.3f} / {v['corner_err_px_median']:.3f} / "
                      f"{v['corner_err_px_p95']:.3f} | {v['t_err_mm_median']:.1f} mm ({v['t_err_pct_of_distance_median']:.2f} %) | "
                      f"{v['rot_err_deg_median']:.2f} / {v['rot_err_deg_p95']:.2f} deg | {v['sec_per_frame']:.2f} |")
        md.append("")
        md += [f"Same {scen} tags for every detector (only tag views all detectors found):", "",
               "| detector | corner err. median (px) | position err. median | rotation err. median / p95 |",
               "|---|---|---|---|"]
        for d, v in res["tags_found_by_every_detector"][scen].items():
            md.append(f"| {d} | {v['corner_err_px_median']:.3f} | {v['t_err_mm_median']:.1f} mm "
                      f"({v['t_err_pct_of_distance_median']:.2f} %) | {v['rot_err_deg_median']:.2f} / {v['rot_err_deg_p95']:.2f} deg |")
        md.append("")
    (out / "results.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
