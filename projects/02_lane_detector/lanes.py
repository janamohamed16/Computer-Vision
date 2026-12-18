"""Ring-Road Lane & Vehicle-Edge Detector (Project 2).

An explainable, classical lane detector: every step can be inspected.

    grayscale + blur -> Canny -> trapezoidal ROI -> HoughLinesP
    -> slope-based left/right split -> length-weighted line fit
    -> temporal smoothing (EMA) -> lane-departure offset

Usage:
    python lanes.py dashcam.mp4 -o outputs/annotated.mp4 --report outputs/report.json
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # this folder, for cvcommon/

import cv2
import numpy as np

from cvcommon.io import VideoWriter, put_label, read_frames, video_fps


@dataclass
class LaneConfig:
    # ROI trapezoid as fractions of width/height: bottom-left, top-left, top-right, bottom-right
    roi: tuple = ((0.05, 0.95), (0.42, 0.62), (0.58, 0.62), (0.95, 0.95))
    y_top: float = 0.64              # how far up the lane lines are drawn
    min_abs_slope: float = 0.4       # reject near-horizontal segments (shadows, cars)
    max_abs_slope: float = 4.0
    canny_low: int = 50
    canny_high: int = 150
    hough_threshold: int = 25
    min_line_len: float = 0.03       # fraction of frame width
    max_line_gap: float = 0.03
    smoothing: float = 0.75          # EMA factor (0 = no smoothing)
    max_missing: int = 10            # frames to keep a lane after it disappears
    lane_width_m: float = 3.5        # Egyptian highway lane width, used for metres
    warn_frac: float = 0.25          # warn when offset > this fraction of half-lane


@dataclass
class LaneState:
    fit: np.ndarray | None = None    # x = a*y + b  (a, b)
    missing: int = 0


@dataclass
class FrameResult:
    left: np.ndarray | None
    right: np.ndarray | None
    offset_m: float | None           # + = car is right of lane centre
    departure: bool
    n_segments: int
    edges: np.ndarray = field(repr=False, default=None)


class LaneDetector:
    def __init__(self, cfg: LaneConfig | None = None):
        self.cfg = cfg or LaneConfig()
        self.left, self.right = LaneState(), LaneState()

    # -- individual, testable stages ------------------------------------
    def preprocess(self, frame: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # boost white/yellow paint relative to asphalt (helps at night/in shade)
        hls = cv2.cvtColor(frame, cv2.COLOR_BGR2HLS)
        yellow = cv2.inRange(hls, (15, 60, 80), (35, 255, 255))
        gray = cv2.max(gray, yellow)
        gray = cv2.createCLAHE(2.0, (8, 8)).apply(gray)
        return cv2.GaussianBlur(gray, (5, 5), 0)

    def roi_mask(self, shape) -> np.ndarray:
        h, w = shape[:2]
        poly = np.array([[x * w, y * h] for x, y in self.cfg.roi], np.int32)
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [poly], 255)
        return m

    def segments(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        c = self.cfg
        edges = cv2.Canny(self.preprocess(frame), c.canny_low, c.canny_high)
        edges = cv2.bitwise_and(edges, self.roi_mask(frame.shape))
        w = frame.shape[1]
        segs = cv2.HoughLinesP(edges, 1, np.pi / 180, c.hough_threshold,
                               minLineLength=c.min_line_len * w, maxLineGap=c.max_line_gap * w)
        return (np.empty((0, 4)) if segs is None else segs.reshape(-1, 4).astype(np.float64)), edges

    def split(self, segs: np.ndarray, width: int) -> tuple[np.ndarray, np.ndarray]:
        """Image y grows downward: left lane has negative slope, right positive."""
        if len(segs) == 0:
            return segs, segs
        dx = segs[:, 2] - segs[:, 0]
        dy = segs[:, 3] - segs[:, 1]
        slope = dy / np.where(np.abs(dx) < 1e-6, 1e-6, dx)
        ok = (np.abs(slope) > self.cfg.min_abs_slope) & (np.abs(slope) < self.cfg.max_abs_slope)
        mid_x = (segs[:, 0] + segs[:, 2]) / 2
        left = segs[ok & (slope < 0) & (mid_x < 0.6 * width)]
        right = segs[ok & (slope > 0) & (mid_x > 0.4 * width)]
        return left, right

    @staticmethod
    def fit(segs: np.ndarray) -> np.ndarray | None:
        """Fit x = a*y + b, each segment weighted by its length."""
        if len(segs) == 0:
            return None
        xs = np.concatenate([segs[:, 0], segs[:, 2]])
        ys = np.concatenate([segs[:, 1], segs[:, 3]])
        lens = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
        w = np.concatenate([lens, lens])
        if np.ptp(ys) < 5:
            return None
        return np.polyfit(ys, xs, 1, w=np.sqrt(w))

    def _smooth(self, st: LaneState, new: np.ndarray | None) -> np.ndarray | None:
        if new is None:
            st.missing += 1
            if st.missing > self.cfg.max_missing:
                st.fit = None
            return st.fit
        st.missing = 0
        a = self.cfg.smoothing
        st.fit = new if st.fit is None else a * st.fit + (1 - a) * new
        return st.fit

    # -- full frame ----------------------------------------------------
    def process(self, frame: np.ndarray) -> FrameResult:
        h, w = frame.shape[:2]
        segs, edges = self.segments(frame)
        ls, rs = self.split(segs, w)
        left = self._smooth(self.left, self.fit(ls))
        right = self._smooth(self.right, self.fit(rs))
        offset, warn = None, False
        if left is not None and right is not None:
            yb = h - 1
            xl, xr = np.polyval(left, yb), np.polyval(right, yb)
            if xr > xl:
                m_per_px = self.cfg.lane_width_m / (xr - xl)
                offset = float((w / 2 - (xl + xr) / 2) * m_per_px)
                warn = abs(offset) > self.cfg.warn_frac * self.cfg.lane_width_m / 2
        return FrameResult(left, right, offset, warn, len(segs), edges)

    def draw(self, frame: np.ndarray, r: FrameResult) -> np.ndarray:
        h, w = frame.shape[:2]
        out = frame.copy()
        y0, y1 = int(self.cfg.y_top * h), h - 1
        overlay = out.copy()
        pts = []
        for fit, col in ((r.left, (255, 0, 0)), (r.right, (0, 0, 255))):
            if fit is None:
                continue
            p0 = (int(np.polyval(fit, y0)), y0)
            p1 = (int(np.polyval(fit, y1)), y1)
            cv2.line(out, p0, p1, col, 6, cv2.LINE_AA)
            pts.append((p0, p1))
        if len(pts) == 2:
            poly = np.array([pts[0][0], pts[0][1], pts[1][1], pts[1][0]], np.int32)
            cv2.fillPoly(overlay, [poly], (0, 200, 0) if not r.departure else (0, 0, 255))
            out = cv2.addWeighted(overlay, 0.25, out, 0.75, 0)
        roi = np.array([[x * w, y * h] for x, y in self.cfg.roi], np.int32)
        cv2.polylines(out, [roi], True, (0, 255, 255), 1)
        if r.offset_m is not None:
            side = "right" if r.offset_m > 0 else "left"
            txt = f"offset {abs(r.offset_m):.2f} m {side}"
            put_label(out, txt, (20, 40), 0.8, (255, 255, 255), (0, 0, 180) if r.departure else (0, 0, 0), 2)
            if r.departure:
                put_label(out, "LANE DEPARTURE WARNING", (20, 80), 0.9, (255, 255, 255), (0, 0, 255), 2)
        else:
            put_label(out, "lane not found", (20, 40), 0.8)
        return out


def run_video(src: str, out_path: str | None = None, cfg: LaneConfig | None = None) -> dict:
    """Process a clip; returns a robustness summary (detection rate etc.)."""
    det = LaneDetector(cfg)
    n = both = warns = 0
    offsets = []
    writer = VideoWriter(out_path, video_fps(src)) if out_path else None
    for frame in read_frames(src):
        r = det.process(frame)
        n += 1
        if r.left is not None and r.right is not None:
            both += 1
            if r.offset_m is not None:
                offsets.append(r.offset_m)
        warns += r.departure
        if writer:
            writer.write(det.draw(frame, r))
    if writer:
        writer.close()
    return {"source": str(src), "frames": n,
            "both_lanes_rate": both / max(n, 1),
            "departure_frames": warns,
            "mean_abs_offset_m": float(np.mean(np.abs(offsets))) if offsets else None,
            "offset_std_m": float(np.std(offsets)) if offsets else None}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("videos", nargs="+", help="one or more clips (e.g. a day and a night clip)")
    ap.add_argument("-o", "--out-dir", default="outputs")
    ap.add_argument("--report", help="write a JSON robustness report here")
    a = ap.parse_args(argv)
    reports = []
    for v in a.videos:
        out = Path(a.out_dir) / (Path(v).stem + "_lanes.mp4")
        rep = run_video(v, str(out))
        reports.append(rep)
        print(f"{Path(v).name}: {rep['frames']} frames, both lanes {100 * rep['both_lanes_rate']:.1f}%, "
              f"departure frames {rep['departure_frames']} -> {out}")
    if a.report:
        Path(a.report).parent.mkdir(parents=True, exist_ok=True)
        Path(a.report).write_text(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
