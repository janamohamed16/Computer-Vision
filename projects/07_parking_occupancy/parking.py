"""Smart Parking Occupancy Counter (Project 7).

Pipeline: one-time bay ROI definition (JSON polygons) -> per-bay features
(edge density, and MOG2 foreground fraction) -> per-bay occupancy decision
-> temporal smoothing (a bay changes state only after it has looked different
for ``hold`` consecutive frames: people walking through do not flip it)
-> occupancy log + occupancy-rate chart (stretch goal).

Usage:
    python parking.py grid --corners "100,200;900,200;900,350;100,350" --n 10 --prefix A -o bays.json
    python parking.py run lot.mp4 --bays bays.json -o outputs/ [--method edge|mog2|both]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # this folder, for cvcommon/

import cv2
import numpy as np

from cvcommon.geometry import order_points
from cvcommon.io import VideoWriter, put_label, read_frames, video_fps


@dataclass
class Bay:
    id: str
    polygon: np.ndarray            # (K, 2) int32
    mask: np.ndarray | None = None
    area: int = 0


def load_bays(path: str | Path) -> list[Bay]:
    data = json.loads(Path(path).read_text())
    return [Bay(b["id"], np.array(b["polygon"], np.int32)) for b in data]


def save_bays(bays: list[Bay], path: str | Path) -> None:
    Path(path).write_text(json.dumps([{"id": b.id, "polygon": b.polygon.tolist()} for b in bays], indent=2))


def grid_bays(corners: np.ndarray, n: int, prefix: str = "A") -> list[Bay]:
    """Split a row of bays (quad TL TR BR BL) into ``n`` equal bays along its length."""
    tl, tr, br, bl = order_points(corners)
    bays = []
    for k in range(n):
        a, b = k / n, (k + 1) / n
        poly = np.array([tl + a * (tr - tl), tl + b * (tr - tl), bl + b * (br - bl), bl + a * (br - bl)])
        bays.append(Bay(f"{prefix}{k + 1}", poly.round().astype(np.int32)))
    return bays


def prepare_masks(bays: list[Bay], shape) -> None:
    for b in bays:
        m = np.zeros(shape[:2], np.uint8)
        cv2.fillPoly(m, [b.polygon], 255)
        # shrink a little so painted bay lines don't count as edges
        b.mask = cv2.erode(m, np.ones((7, 7), np.uint8))
        b.area = max(int(cv2.countNonZero(b.mask)), 1)


def edge_density(gray: np.ndarray, bays: list[Bay]) -> np.ndarray:
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    v = float(np.median(blur))
    edges = cv2.Canny(blur, int(max(10, 0.5 * v)), int(min(255, 1.2 * v)))
    return np.array([cv2.countNonZero(cv2.bitwise_and(edges, b.mask)) / b.area for b in bays])


def foreground_fraction(fg: np.ndarray, bays: list[Bay]) -> np.ndarray:
    return np.array([cv2.countNonZero(cv2.bitwise_and(fg, b.mask)) / b.area for b in bays])


@dataclass
class OccupancyConfig:
    method: str = "edge"          # "edge" | "mog2" | "both"
    edge_thresh: float = 0.06     # fraction of edge pixels inside a bay
    fg_thresh: float = 0.35       # fraction of foreground pixels
    hold: int = 8                 # frames a new state must persist
    mog2_warmup: int = 30         # frames to learn the (empty-ish) background
    mog2_lr: float = 2e-4         # very slow learning so parked cars stay foreground


@dataclass
class OccupancyTracker:
    bays: list[Bay]
    cfg: OccupancyConfig = field(default_factory=OccupancyConfig)

    def __post_init__(self):
        n = len(self.bays)
        self.state = np.zeros(n, bool)
        self.pending = np.zeros(n, int)
        self.frame_idx = 0
        self.mog = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=25, detectShadows=True)

    def prime(self, empty_frame: np.ndarray, reps: int = 50) -> None:
        """Teach MOG2 the background from a photo of the *empty* car park.

        Without this, cars already parked when the clip starts are learned
        as background and their bays read as free.
        """
        for _ in range(reps):
            self.mog.apply(empty_frame, learningRate=-1)
        self.cfg.mog2_warmup = 0

    def raw(self, frame: np.ndarray) -> tuple[np.ndarray, dict]:
        if self.bays[0].mask is None:
            prepare_masks(self.bays, frame.shape)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        feats = {}
        votes = []
        if self.cfg.method in ("edge", "both"):
            feats["edge"] = edge_density(gray, self.bays)
            votes.append(feats["edge"] > self.cfg.edge_thresh)
        if self.cfg.method in ("mog2", "both"):
            lr = -1 if self.frame_idx < self.cfg.mog2_warmup else self.cfg.mog2_lr
            fg = self.mog.apply(frame, learningRate=lr)
            fg = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)[1]   # drop shadows (127)
            fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            feats["fg"] = foreground_fraction(fg, self.bays)
            if self.frame_idx >= self.cfg.mog2_warmup:
                votes.append(feats["fg"] > self.cfg.fg_thresh)
        if not votes:
            return self.state.copy(), feats
        raw = votes[0] if len(votes) == 1 else (votes[0] & votes[1])
        return raw, feats

    def update(self, frame: np.ndarray) -> np.ndarray:
        raw, self.last_features = self.raw(frame)
        changed = raw != self.state
        self.pending = np.where(changed, self.pending + 1, 0)
        flip = self.pending >= self.cfg.hold
        if self.frame_idx < self.cfg.hold:     # start-up: trust the first frames directly
            flip = changed
        self.state = np.where(flip, raw, self.state)
        self.pending[flip] = 0
        self.frame_idx += 1
        return self.state.copy()

    def draw(self, frame: np.ndarray) -> np.ndarray:
        out = frame.copy()
        overlay = frame.copy()
        for b, occ in zip(self.bays, self.state):
            col = (0, 0, 230) if occ else (0, 200, 0)
            cv2.fillPoly(overlay, [b.polygon], col)
            cv2.polylines(out, [b.polygon], True, col, 2)
        out = cv2.addWeighted(overlay, 0.3, out, 0.7, 0)
        for b in self.bays:
            c = b.polygon.mean(0).astype(int)
            put_label(out, b.id, (int(c[0]) - 10, int(c[1])), 0.45)
        free = int((~self.state).sum())
        put_label(out, f"free {free}/{len(self.bays)}", (10, 30), 0.8, thickness=2)
        return out


def run(video: str, bays: list[Bay], out_dir: str | Path, cfg: OccupancyConfig | None = None,
        write_video: bool = True, empty_frame: np.ndarray | None = None) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fps = video_fps(video)
    tr = OccupancyTracker(bays, cfg or OccupancyConfig())
    if empty_frame is not None:
        tr.prime(empty_frame)
    writer = VideoWriter(out_dir / "annotated.mp4", fps) if write_video else None
    rows = []
    for i, frame in enumerate(read_frames(video)):
        st = tr.update(frame)
        rows.append([round(i / fps, 2)] + st.astype(int).tolist())
        if writer:
            writer.write(tr.draw(frame))
    if writer:
        writer.close()
    with open(out_dir / "occupancy_log.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_seconds"] + [b.id for b in bays])
        w.writerows(rows)
    arr = np.array([r[1:] for r in rows])
    rate = arr.mean(1) if len(arr) else np.array([])
    plot_rate(np.array([r[0] for r in rows]), rate, out_dir / "occupancy_rate.png")
    return {"frames": len(rows), "mean_occupancy_rate": float(rate.mean()) if len(rate) else 0.0,
            "peak_occupancy_rate": float(rate.max()) if len(rate) else 0.0,
            "final_state": dict(zip([b.id for b in bays], arr[-1].tolist())) if len(arr) else {}}


def plot_rate(t: np.ndarray, rate: np.ndarray, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(t, 100 * rate, color="#3366cc")
    ax.fill_between(t, 0, 100 * rate, alpha=0.15, color="#3366cc")
    ax.set_ylim(0, 100); ax.set_xlabel("time (s)"); ax.set_ylabel("occupied %")
    ax.set_title("Car park occupancy rate")
    ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def _parse_pts(s: str) -> np.ndarray:
    return np.array([[float(v) for v in p.split(",")] for p in s.split(";")], np.float32)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("grid", help="create bay polygons for one row of bays")
    g.add_argument("--corners", required=True, help="row quad 'x,y;x,y;x,y;x,y'")
    g.add_argument("--n", type=int, required=True)
    g.add_argument("--prefix", default="A")
    g.add_argument("--append", help="existing bays.json to extend")
    g.add_argument("-o", "--out", default="bays.json")
    r = sub.add_parser("run", help="run on a video")
    r.add_argument("video")
    r.add_argument("--bays", required=True)
    r.add_argument("--method", choices=["edge", "mog2", "both"], default="edge")
    r.add_argument("--edge-thresh", type=float, default=0.06)
    r.add_argument("--hold", type=int, default=8)
    r.add_argument("--empty", help="photo of the empty car park (strongly recommended for mog2)")
    r.add_argument("-o", "--out", default="outputs")
    a = ap.parse_args(argv)
    if a.cmd == "grid":
        bays = load_bays(a.append) if a.append else []
        bays += grid_bays(_parse_pts(a.corners), a.n, a.prefix)
        save_bays(bays, a.out)
        print(f"{len(bays)} bays -> {a.out}")
    else:
        cfg = OccupancyConfig(method=a.method, edge_thresh=a.edge_thresh, hold=a.hold)
        empty = cv2.imread(a.empty) if a.empty else None
        rep = run(a.video, load_bays(a.bays), a.out, cfg, empty_frame=empty)
        print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
