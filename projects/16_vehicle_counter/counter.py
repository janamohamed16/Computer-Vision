"""Cairo Junction Vehicle Counter & Classifier (Project 16).

Pipeline (Week 12-13):
    MOG2 background subtraction (shadows removed) -> morphological cleanup
    -> blobs -> multi-object tracking (Hungarian matching on centroid distance)
    -> line-crossing counter with direction -> per-track class
       (transfer-learned CNN on the track's crops, majority vote; or a
       ground-plane size heuristic when no model is given)
    -> per-class tallies + speed estimate from the calibrated ground plane
       (stretch goal: image -> metres homography from 4 measured points).

Usage:
    python counter.py junction.mp4 --line "100,400;1180,400" \
        [--model runs/vehicles/model.pt] [--ground ground.json] -o outputs/
    python counter.py junction.mp4 --line ... --save-crops crops/   # crops to label for training

ground.json: {"image": [[x,y] x4], "world_m": [[X,Y] x4]}  (e.g. lane-marking corners)
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # this folder, for cvcommon/

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from cvcommon.io import VideoWriter, imwrite, put_label, read_frames, video_fps

CLASSES = ["bus", "car", "motorcycle", "truck"]
COLORS = {"car": (0, 200, 0), "bus": (0, 140, 255), "truck": (255, 80, 0), "motorcycle": (255, 0, 255),
          "unknown": (200, 200, 200)}


# --------------------------------------------------------------- detection
class BlobDetector:
    def __init__(self, min_area: int = 150, history: int = 300, var_threshold: float = 32):
        self.mog = cv2.createBackgroundSubtractorMOG2(history, var_threshold, detectShadows=True)
        self.min_area = min_area

    def __call__(self, frame: np.ndarray) -> tuple[list[tuple[int, int, int, int]], np.ndarray]:
        fg = self.mog.apply(frame)
        fg = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)[1]           # shadows (127) -> background
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
        fg = cv2.dilate(fg, np.ones((3, 3), np.uint8))
        cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = [cv2.boundingRect(c) for c in cnts if cv2.contourArea(c) >= self.min_area]
        return boxes, fg


# ---------------------------------------------------------------- tracking
@dataclass
class Track:
    id: int
    box: tuple
    history: list = field(default_factory=list)      # (frame, cx, cy_bottom)
    crops: list = field(default_factory=list)        # (area, crop)
    boxes: list = field(default_factory=list)        # every box seen
    missed: int = 0
    counted: bool = False
    direction: str | None = None
    label: str = "unknown"
    speed_kmh: float | None = None

    @property
    def anchor(self) -> tuple[float, float]:
        x, y, w, h = self.box
        return x + w / 2, y + h                       # bottom centre ~ ground contact


class Tracker:
    def __init__(self, max_dist: float = 80, max_missed: int = 8, keep_crops: int = 5):
        self.tracks: dict[int, Track] = {}
        self.next_id = 0
        self.max_dist, self.max_missed, self.keep_crops = max_dist, max_missed, keep_crops
        self.finished: list[Track] = []

    def update(self, boxes, frame_idx: int, frame: np.ndarray) -> list[Track]:
        ids = list(self.tracks)
        cents = np.array([[b[0] + b[2] / 2, b[1] + b[3] / 2] for b in boxes]).reshape(-1, 2)
        tc = np.array([[t.box[0] + t.box[2] / 2, t.box[1] + t.box[3] / 2] for t in self.tracks.values()]).reshape(-1, 2)
        matched_t, matched_d = set(), set()
        if len(ids) and len(boxes):
            # predict with last velocity for better association
            pred = tc.copy()
            for k, i in enumerate(ids):
                h = self.tracks[i].history
                if len(h) >= 2:
                    pred[k] += np.array([h[-1][1] - h[-2][1], h[-1][2] - h[-2][2]])
            D = np.linalg.norm(pred[:, None] - cents[None], axis=2)
            r, c = linear_sum_assignment(D)
            for a, b in zip(r, c):
                if D[a, b] <= self.max_dist:
                    self._assign(self.tracks[ids[a]], boxes[b], frame_idx, frame)
                    matched_t.add(ids[a]); matched_d.add(b)
        for i in ids:
            if i not in matched_t:
                self.tracks[i].missed += 1
                if self.tracks[i].missed > self.max_missed:
                    self.finished.append(self.tracks.pop(i))
        for b, box in enumerate(boxes):
            if b not in matched_d:
                t = Track(self.next_id, box)
                self.next_id += 1
                self._assign(t, box, frame_idx, frame)
                self.tracks[t.id] = t
        return list(self.tracks.values())

    def _assign(self, t: Track, box, frame_idx: int, frame: np.ndarray) -> None:
        t.box, t.missed = box, 0
        t.boxes.append(box)
        ax, ay = box[0] + box[2] / 2, box[1] + box[3]
        t.history.append((frame_idx, ax, ay))
        x, y, w, h = box
        area = w * h
        if len(t.crops) < self.keep_crops or area > min(a for a, _ in t.crops):
            crop = frame[max(0, y):y + h, max(0, x):x + w].copy()
            t.crops.append((area, crop))
            t.crops = sorted(t.crops, key=lambda c: -c[0])[:self.keep_crops]

    def flush(self) -> None:
        self.finished += list(self.tracks.values())
        self.tracks.clear()


# --------------------------------------------------------------- counting
def side_of_line(p, a, b) -> float:
    return float(np.sign((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])))


class GroundPlane:
    """Image -> world (metres) homography for speed and size estimates."""

    def __init__(self, image_pts, world_pts):
        self.H = cv2.getPerspectiveTransform(np.float32(image_pts), np.float32(world_pts))

    @classmethod
    def load(cls, path: str | Path) -> "GroundPlane":
        d = json.loads(Path(path).read_text())
        return cls(d["image"], d["world_m"])

    def to_world(self, pts) -> np.ndarray:
        return cv2.perspectiveTransform(np.float32(pts).reshape(-1, 1, 2), self.H).reshape(-1, 2)


def estimate_speed(track: Track, ground: GroundPlane, fps: float, min_frames: int = 5) -> float | None:
    if len(track.history) < min_frames:
        return None
    h = np.array(track.history)
    w = ground.to_world(h[:, 1:3])
    # robust: displacement over elapsed time across the central half of the track,
    # where the vehicle is fully visible (boxes grow/shrink while entering/leaving)
    n = len(w)
    a, b = int(0.25 * n), max(int(0.75 * n), int(0.25 * n) + 2) - 1
    dist = np.linalg.norm(w[b] - w[a])
    dt = (h[b, 0] - h[a, 0]) / fps
    return float(dist / dt * 3.6) if dt > 0 else None


def size_heuristic(track: Track, ground: GroundPlane | None, frame_shape=None) -> str:
    """Fallback class from the vehicle's length on the ground (or its pixel area).

    Uses the 75th percentile over the track so boxes cut by the image border
    or merged for a frame do not dominate.
    """
    boxes = np.array(track.boxes, np.float32).reshape(-1, 4)
    if ground is not None and len(boxes):
        x0, y0, x1, y1 = boxes[:, 0], boxes[:, 1], boxes[:, 0] + boxes[:, 2], boxes[:, 1] + boxes[:, 3]
        bl, br, tl = ground.to_world(np.c_[x0, y1]), ground.to_world(np.c_[x1, y1]), ground.to_world(np.c_[x0, y0])
        # footprint extent along both image axes; the larger one is the vehicle length
        # (on a real camera the vertical extent includes the vehicle's height: tune thresholds)
        ext = np.maximum(np.linalg.norm(br - bl, axis=1), np.linalg.norm(tl - bl, axis=1))
        length = float(np.percentile(ext, 75))
        if length < 3.0:
            return "motorcycle"
        if length < 6.5:
            return "car"
        if length < 10.0:
            return "truck"
        return "bus"
    a = float(np.percentile(boxes[:, 2] * boxes[:, 3], 75)) if len(boxes) else 0.0
    return "motorcycle" if a < 800 else "car" if a < 4000 else "truck" if a < 9000 else "bus"


class CropClassifier:
    def __init__(self, model_path: str | Path):
        from cvcommon import dl
        self.dl = dl
        self.model, self.meta = dl.load_checkpoint(model_path)

    def __call__(self, crops: list[np.ndarray]) -> str:
        votes = Counter()
        for c in crops:
            if c.size == 0:
                continue
            p = self.dl.predict_image(self.model, self.meta, c)
            votes[max(p, key=p.get)] += 1
        return votes.most_common(1)[0][0] if votes else "unknown"


@dataclass
class CounterResult:
    counts: dict
    by_direction: dict
    speeds_kmh: dict
    tracks: int


def run(video: str, line: tuple, out_dir: str | Path | None = None, model: str | None = None,
        ground: GroundPlane | None = None, save_crops: str | Path | None = None,
        min_area: int = 150, max_dist: float = 80) -> CounterResult:
    a, b = line
    fps = video_fps(video)
    det, trk = BlobDetector(min_area), Tracker(max_dist)
    clf = CropClassifier(model) if model else None
    counted: list[Track] = []
    writer = VideoWriter(Path(out_dir) / "annotated.mp4", fps) if out_dir else None
    tally = Counter()

    def classify(t: Track) -> None:
        crops = [c for _, c in t.crops]
        t.label = clf(crops) if clf else size_heuristic(t, ground)
        if ground is not None:
            t.speed_kmh = estimate_speed(t, ground, fps)

    for i, frame in enumerate(read_frames(video)):
        boxes, _ = det(frame)
        if i < 5:            # let MOG2 learn the background first
            continue
        for t in trk.update(boxes, i, frame):
            if t.counted or len(t.history) < 2:
                continue
            s0 = side_of_line(t.history[-2][1:], a, b)
            s1 = side_of_line(t.history[-1][1:], a, b)
            if s0 != s1 and s0 != 0 and s1 != 0:
                t.counted = True
                t.direction = "A->B" if s0 < s1 else "B->A"
                classify(t)                 # provisional label for the live overlay
                counted.append(t)
                tally[t.label] += 1
        if writer:
            out = frame.copy()
            cv2.line(out, tuple(map(int, a)), tuple(map(int, b)), (0, 255, 255), 2)
            for t in trk.tracks.values():
                x, y, w, h = t.box
                col = COLORS.get(t.label, (255, 255, 255)) if t.counted else (180, 180, 180)
                cv2.rectangle(out, (x, y), (x + w, y + h), col, 2)
                txt = f"#{t.id} {t.label if t.counted else ''}"
                if t.speed_kmh:
                    txt += f" {t.speed_kmh:.0f}km/h"
                put_label(out, txt, (x, y - 2), 0.45)
            y0 = 25
            for c in CLASSES:
                put_label(out, f"{c}: {tally[c]}", (10, y0), 0.6)
                y0 += 24
            writer.write(out)
    trk.flush()
    if writer:
        writer.close()
    # final labels use every crop collected over the whole track
    for t in counted:
        classify(t)
        if save_crops:
            for k, (_, c) in enumerate(t.crops):
                if c.size:
                    imwrite(Path(save_crops) / t.label / f"track{t.id:04d}_{k}.jpg", c)
    counts = Counter(t.label for t in counted)
    by_dir = defaultdict(Counter)
    for t in counted:
        by_dir[t.direction][t.label] += 1
    speeds = defaultdict(list)
    for t in counted:
        if t.speed_kmh is not None:
            speeds[t.label].append(round(t.speed_kmh, 1))
    res = CounterResult(dict(counts), {k: dict(v) for k, v in by_dir.items()}, dict(speeds), len(counted))
    if out_dir:
        Path(out_dir, "counts.json").write_text(json.dumps(res.__dict__, indent=2))
    return res


def _pts(s: str):
    return tuple(tuple(float(v) for v in p.split(",")) for p in s.split(";"))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--line", required=True, help="counting line 'x1,y1;x2,y2'")
    ap.add_argument("--model", help="vehicle classifier checkpoint (train_classifier.py)")
    ap.add_argument("--ground", help="ground.json for speed (image->metres homography)")
    ap.add_argument("--save-crops", help="write per-track crops here (for labelling)")
    ap.add_argument("--min-area", type=int, default=150)
    ap.add_argument("-o", "--out", default="outputs")
    a = ap.parse_args(argv)
    g = GroundPlane.load(a.ground) if a.ground else None
    res = run(a.video, _pts(a.line), a.out, a.model, g, a.save_crops, a.min_area)
    print(json.dumps(res.__dict__, indent=2))


if __name__ == "__main__":
    main()
