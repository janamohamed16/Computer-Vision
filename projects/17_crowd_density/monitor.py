"""Hajj/Umrah Crowd Density Estimator (Project 17): heat map + safety level,
and for video the RATE of increase (stretch goal).

    python monitor.py crowd.jpg --method blob --head-px 12 --area-m2 400 -o outputs/
    python monitor.py crowd.mp4 --method cnn --model runs/csrnet/csrnet.pt --area-m2 400 -o outputs/

Safety levels use people per square metre of the visible ground, so give
``--area-m2`` (the visible floor area) or ``--ground ground.json`` (image ->
metres homography; the area is then computed per cell, which handles
perspective). Defaults: < 2 /m^2 safe, 2-4 caution, > 4 overcrowded
(edit ``LEVELS``; follow your authority's guidance in real deployments).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2
import numpy as np

import density as dn
from cvcommon.io import VideoWriter, imread, imwrite, put_label, read_frames, video_fps

LEVELS = [(2.0, "SAFE", (0, 170, 0)), (4.0, "CAUTION", (0, 170, 255)), (np.inf, "OVERCROWDED", (0, 0, 230))]


def level(d: float) -> tuple[str, tuple]:
    for lim, name, col in LEVELS:
        if d < lim:
            return name, col
    return LEVELS[-1][1], LEVELS[-1][2]


class Estimator:
    def __init__(self, method: str, model: str | None = None, head_px: float = 10.0,
                 texture: dn.TextureRegressor | None = None):
        self.method, self.head_px, self.texture = method, head_px, texture
        if method == "cnn":
            from train_cnn import load_model
            self.model, self.scale = load_model(model)

    def density(self, img: np.ndarray) -> np.ndarray:
        """Full-resolution density map (people per pixel) for any method."""
        h, w = img.shape[:2]
        if self.method == "cnn":
            D = dn.predict_density(self.model, img) / self.scale
        elif self.method == "texture":
            D = self.texture.predict_map(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        else:
            pts = dn.count_blobs(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), self.head_px)
            return dn.density_map(pts, (h, w), sigma=self.head_px)
        total = D.sum()
        D = cv2.resize(D, (w, h), interpolation=cv2.INTER_LINEAR)
        return D * (total / max(D.sum(), 1e-9))        # keep the count after upsampling


def area_map(shape, area_m2: float | None, ground: str | None) -> np.ndarray | None:
    """Square metres covered by each pixel."""
    h, w = shape
    if ground:
        d = json.loads(Path(ground).read_text())
        H = cv2.getPerspectiveTransform(np.float32(d["image"]), np.float32(d["world_m"]))
        # local Jacobian determinant of the homography = m^2 per pixel
        ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
        den = H[2, 0] * xs + H[2, 1] * ys + H[2, 2]
        return (np.abs(np.linalg.det(H)) / np.abs(den) ** 3).astype(np.float32)
    if area_m2:
        return np.full((h, w), area_m2 / (h * w), np.float32)
    return None


@dataclass
class FrameReport:
    count: float
    peak_density: float | None        # people / m^2 in the densest cell
    level: str


def analyse(img: np.ndarray, est: Estimator, areas: np.ndarray | None, cell: int = 64
            ) -> tuple[FrameReport, np.ndarray]:
    D = est.density(img)
    count = float(D.sum())
    out = img.copy()
    peak = None
    worst = "N/A"
    if areas is not None:
        H, W = img.shape[0] // cell, img.shape[1] // cell
        ppl = D[:H * cell, :W * cell].reshape(H, cell, W, cell).sum((1, 3))
        m2 = areas[:H * cell, :W * cell].reshape(H, cell, W, cell).sum((1, 3))
        dens = ppl / np.maximum(m2, 1e-6)
        peak = float(dens.max())
        worst, _ = level(peak)
        overlay = out.copy()
        for i in range(H):
            for j in range(W):
                _, col = level(dens[i, j])
                if ppl[i, j] > 0.3:
                    cv2.rectangle(overlay, (j * cell, i * cell), ((j + 1) * cell, (i + 1) * cell), col, -1)
        out = cv2.addWeighted(overlay, 0.25, out, 0.75, 0)
    heat = D / max(D.max(), 1e-9)
    colored = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_JET)
    out = np.where(heat[..., None] > 0.05, cv2.addWeighted(out, 0.5, colored, 0.5, 0), out)
    _, col = level(peak) if peak is not None else ("N/A", (80, 80, 80))
    txt = f"count {count:.0f}" + (f" | peak {peak:.1f}/m2 | {worst}" if peak is not None else "")
    put_label(out, txt, (10, 30), 0.8, (255, 255, 255), col, 2)
    return FrameReport(count, peak, worst), out


class RateMonitor:
    """Least-squares slope of the count over a sliding window (people / minute).

    The rate of increase is the more actionable signal: a crowd that is
    filling quickly needs intervention before the density limit is reached.
    """

    def __init__(self, fps: float, window_s: float = 10.0, alarm_per_min: float = 60.0):
        self.fps, self.n, self.alarm = fps, max(3, int(window_s * fps)), alarm_per_min
        self.t, self.c = [], []

    def update(self, frame_idx: int, count: float) -> tuple[float, bool]:
        self.t.append(frame_idx / self.fps); self.c.append(count)
        self.t, self.c = self.t[-self.n:], self.c[-self.n:]
        if len(self.t) < 3:
            return 0.0, False
        slope = float(np.polyfit(self.t, self.c, 1)[0]) * 60
        return slope, slope > self.alarm


def run_video(src: str, est: Estimator, out_dir: Path, area_m2=None, ground=None,
              every: int = 1, window_s: float = 10.0, alarm_per_min: float = 60.0) -> list[dict]:
    fps = video_fps(src) / every
    mon = RateMonitor(fps, window_s, alarm_per_min)
    rows, areas = [], None
    with VideoWriter(out_dir / "monitor.mp4", fps) as w:
        for i, frame in enumerate(read_frames(src)):
            if i % every:
                continue
            if areas is None:
                areas = area_map(frame.shape[:2], area_m2, ground)
            rep, vis = analyse(frame, est, areas)
            rate, alarm = mon.update(i // every, rep.count)
            put_label(vis, f"rate {rate:+.0f} people/min", (10, 65), 0.7, (255, 255, 255),
                      (0, 0, 230) if alarm else (60, 60, 60), 2)
            if alarm:
                put_label(vis, "RAPID INCREASE", (10, 100), 0.8, (255, 255, 255), (0, 0, 230), 2)
            w.write(vis)
            rows.append({"t_s": round(i / video_fps(src), 2), "count": round(rep.count, 1),
                         "peak_per_m2": None if rep.peak_density is None else round(rep.peak_density, 2),
                         "level": rep.level, "rate_per_min": round(rate, 1), "alarm": alarm})
    with open(out_dir / "timeline.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader(); wr.writerows(rows)
    return rows


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="image or video")
    ap.add_argument("--method", choices=["blob", "cnn"], default="blob")
    ap.add_argument("--model", help="csrnet.pt for --method cnn")
    ap.add_argument("--head-px", type=float, default=10.0, help="typical head diameter in pixels (blob)")
    ap.add_argument("--area-m2", type=float, help="visible ground area in square metres")
    ap.add_argument("--ground", help="ground.json image->metres homography (handles perspective)")
    ap.add_argument("--alarm-rate", type=float, default=60.0, help="people/minute that triggers an alarm")
    ap.add_argument("-o", "--out", default="outputs")
    a = ap.parse_args(argv)
    est = Estimator(a.method, a.model, a.head_px)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if Path(a.input).suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}:
        rows = run_video(a.input, est, out, a.area_m2, a.ground, alarm_per_min=a.alarm_rate)
        print(f"{len(rows)} frames; alarms in {sum(r['alarm'] for r in rows)} frames -> {out}")
    else:
        img = imread(a.input)
        rep, vis = analyse(img, est, area_map(img.shape[:2], a.area_m2, a.ground))
        imwrite(out / f"{Path(a.input).stem}_density.jpg", vis)
        print(rep)


if __name__ == "__main__":
    main()
