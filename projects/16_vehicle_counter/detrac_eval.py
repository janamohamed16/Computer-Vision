"""Train the vehicle classifier and evaluate counting on UA-DETRAC.

    python get_data.py                               # UA-DETRAC -> data/detrac
    python detrac_eval.py train -o runs/detrac_cls   # crop classifier (car / van / bus / others)
    python detrac_eval.py count --model runs/detrac_cls/model.pt -o outputs/detrac

1. Classifier: ImageNet ResNet-18, transfer-learned on vehicle crops from the
   52 training videos (8 more for validation), tested on crops from the 40
   test videos (other cameras and days). Classes follow UA-DETRAC: car, van,
   bus, others (trucks and the rest). Cars are subsampled in training so the
   rare classes are not drowned out; the loss is class-weighted.
2. Counting on 8 test videos (2 sunny, 2 cloudy, 2 rainy, 2 night):
   MOG2 + morphology -> blobs -> tracker -> counting line -> per-track class by majority vote of the
   classifier over the track's largest crops. The ground truth count is
   every annotated vehicle whose box bottom crosses the same line. The line
   is placed automatically from the first 12 s of our own tracks:
   perpendicular to the main traffic direction, through the middle of the
   moving vehicles (what an installer would draw by hand).
   Annotated "ignored regions" (parked cars, far-away traffic that was not
   labelled) are blanked before background subtraction in both.
   Reported: true vs counted vehicles per video and class, counting-event
   precision / recall (a counted crossing matches a true one within 1 s and
   80 px), the class accuracy of matched events, and MOG2 detection
   precision / recall against the annotated boxes (IoU >= 0.5).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # this folder, for cvcommon/

import cv2
import numpy as np

from counter import BlobDetector, CropClassifier, Tracker, side_of_line

HERE = Path(__file__).resolve().parent
CLASSES = ["car", "van", "bus", "others"]
COUNT_VIDEOS = {"MVI_39051": "sunny", "MVI_39271": "sunny", "MVI_40701": "cloudy", "MVI_40854": "cloudy",
                "MVI_40864": "rainy", "MVI_40892": "rainy", "MVI_40743": "night", "MVI_40793": "night"}
LINE_FRAC = 0.6
MIN_TRACK = 6


def train(a):
    from cvcommon import transfer
    rows = transfer.read_split(Path(a.data) / "crops.csv")
    rng = np.random.default_rng(0)
    cars = [r for r in rows if r["split"] == "train" and r["label"] == "car"]
    keep = set(map(id, [cars[i] for i in rng.permutation(len(cars))[:a.max_cars]]))
    rows = [r for r in rows if not (r["split"] == "train" and r["label"] == "car" and id(r) not in keep)]
    print(Counter((r["split"], r["label"]) for r in rows), flush=True)
    transfer.run(rows, CLASSES, a.out, arch="resnet18", img_size=112, head_epochs=40,
                 fine_tune_epochs=a.fine_tune_epochs, unfreeze_blocks=1, balance="loss", batch_size=64)


def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    return inter / (aw * ah + bw * bh - inter + 1e-9)


def in_ignored(box, ignore):
    cx, cy = box[0] + box[2] / 2, box[1] + box[3]
    return any(x <= cx <= x + w and y <= cy <= y + h for x, y, w, h in ignore)


def auto_line(frames, ign, n: int = 300):
    """Counting line from the first n frames, as an installer would draw it:
    perpendicular to the main direction of traffic, through the middle of
    the moving vehicles. Uses only our own MOG2 tracks, no annotations."""
    det, trk = BlobDetector(min_area=400), Tracker(max_dist=70, max_missed=6, keep_crops=1)
    for i, f in enumerate(frames[:n]):
        img = cv2.imread(str(f))
        img[ign > 0] = 127
        trk.update(det(img)[0], i, img)
    trk.flush()
    vecs, pts = [], []
    for t in trk.finished:
        if len(t.history) >= 10:
            h = np.array([p[1:] for p in t.history])
            d = h[-1] - h[0]
            if np.linalg.norm(d) > 40:
                vecs.append(d / np.linalg.norm(d))
                pts.append(h)
    H, W = ign.shape
    if not vecs:
        return (0, LINE_FRAC * H), (W, LINE_FRAC * H)
    # main axis of motion (directions and their opposites count the same)
    V = np.array(vecs)
    _, _, vt = np.linalg.svd(V.T @ V)
    d = vt[0]
    c = np.median(np.concatenate(pts), 0)
    n_ = np.array([-d[1], d[0]])                       # line direction (perpendicular to traffic)
    L = 2 * max(H, W)
    return tuple(c - L * n_), tuple(c + L * n_)


def gt_crossings(ann, line):
    """(frame, x, type, id) for every annotated track whose box bottom crosses the line."""
    last, out = {}, []
    for k in sorted(ann["frames"]):
        for o in ann["frames"][k]:
            x, y, w, h = o["box"]
            p = (x + w / 2, y + h)
            if o["id"] in last and not in_ignored(o["box"], ann["ignore"]):
                s0, s1 = side_of_line(last[o["id"]], *line), side_of_line(p, *line)
                if s0 != s1 and s0 != 0 and o["id"] not in {c[3] for c in out}:
                    out.append((k, p[0], o["type"], o["id"]))
            last[o["id"]] = p
    return out


class CocoDetector:
    """Pretrained COCO detector (torchvision Faster R-CNN, MobileNet-V3 FPN):
    car, bus and truck boxes. Not trained on UA-DETRAC; the comparison point
    for the MOG2 blob detector."""
    KEEP = {3, 6, 8}          # COCO ids: car, bus, truck

    def __init__(self, score: float = 0.5, min_area: int = 400):
        import torch
        from torchvision.models.detection import (FasterRCNN_MobileNet_V3_Large_FPN_Weights,
                                                  fasterrcnn_mobilenet_v3_large_fpn)
        self.torch = torch
        self.model = fasterrcnn_mobilenet_v3_large_fpn(weights=FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT).eval()
        self.score, self.min_area = score, min_area

    def __call__(self, img: np.ndarray):
        x = self.torch.from_numpy(np.ascontiguousarray(img[:, :, ::-1])).permute(2, 0, 1).float() / 255
        with self.torch.no_grad():
            o = self.model([x])[0]
        keep = [i for i, (lab, sc) in enumerate(zip(o["labels"].tolist(), o["scores"].tolist()))
                if sc >= self.score and lab in self.KEEP]
        b, sc = o["boxes"][keep], o["scores"][keep]
        # class-agnostic NMS: the detector's NMS is per class, so a van often comes
        # back twice (as "car" and as "truck"), which the tracker would count twice
        from torchvision.ops import nms
        b = b[nms(b, sc, 0.6)] if len(b) else b
        boxes = []
        for x0, y0, x1, y1 in b.tolist():
            if (x1 - x0) * (y1 - y0) >= self.min_area:
                boxes.append((int(x0), int(y0), int(x1 - x0), int(y1 - y0)))
        return boxes, None


def count_video(frames_dir: Path, ann: dict, clf, out_dir: Path, save_frame: bool, detector: str = "mog2",
                stride: int = 1):
    frames = sorted(frames_dir.glob("img*.jpg"))
    first = cv2.imread(str(frames[0]))
    H, W = first.shape[:2]
    ign = np.zeros((H, W), np.uint8)
    for x, y, w, h in ann["ignore"]:
        cv2.rectangle(ign, (int(x), int(y)), (int(x + w), int(y + h)), 255, -1)
    line = auto_line(frames, ign)
    if detector == "mog2":
        det, trk = BlobDetector(min_area=400), Tracker(max_dist=70, max_missed=6, keep_crops=5)
        min_track = MIN_TRACK
    else:   # a detector sees each frame on its own: no warm-up, and it can skip frames
        det = CocoDetector()
        trk = Tracker(max_dist=70 * stride, max_missed=max(2, 6 // stride), keep_crops=5)
        min_track = max(2, MIN_TRACK // stride)
    counted, det_tp, det_fp, det_fn = [], 0, 0, 0
    snap = None
    for i, f in enumerate(frames):
        if i < 25 or (detector != "mog2" and i % stride):
            if detector == "mog2":     # MOG2 needs every frame (and 1 s of warm-up)
                img = cv2.imread(str(f))
                img[ign > 0] = 127
                det(img)
            continue
        img = cv2.imread(str(f))
        img[ign > 0] = 127
        boxes, _ = det(img)
        k = int(f.stem[3:])
        for t in trk.update(boxes, k, img):
            # a track must be seen for MIN_TRACK frames before it can count:
            # blobs that split for a frame or two would otherwise count twice
            # (6 gave the best crossing F1 on two training videos, 40181 + 40752)
            if t.counted or len(t.history) < min_track:
                continue
            s0, s1 = side_of_line(t.history[-2][1:], *line), side_of_line(t.history[-1][1:], *line)
            if s0 != s1 and s0 != 0 and s1 != 0:
                t.counted = True
                counted.append(t)
        if i % 10 == 0:
            gts = [o["box"] for o in ann["frames"].get(k, []) if not in_ignored(o["box"], ann["ignore"])
                   and o["box"][2] * o["box"][3] >= 400]
            used = set()
            for b in boxes:
                m = max(((iou(b, g), j) for j, g in enumerate(gts) if j not in used), default=(0, -1))
                if m[0] >= 0.5:
                    det_tp += 1
                    used.add(m[1])
                else:
                    det_fp += 1
            det_fn += len(gts) - len(used)
        if save_frame and i == (len(frames) // 2) // 10 * 10:
            snap = (img.copy(), boxes, k)
    trk.flush()
    # classify each counted track from its largest crops
    events = []
    for t in counted:
        t.label = clf([c for _, c in t.crops]) if clf else "car"
        cross = next((h for h0, h in zip(t.history, t.history[1:])
                      if side_of_line(h0[1:], *line) != side_of_line(h[1:], *line)), t.history[-1])
        events.append((cross[0], cross[1], t.label))
    gt = gt_crossings(ann, line)
    # match predicted crossings to true ones (within 25 frames and 80 px)
    used, matched = set(), []
    for e in sorted(events):
        best = None
        for j, g in enumerate(gt):
            if j in used:
                continue
            d = abs(e[0] - g[0]) / 25 + abs(e[1] - g[1]) / 80
            if abs(e[0] - g[0]) <= 25 and abs(e[1] - g[1]) <= 80 and (best is None or d < best[0]):
                best = (d, j)
        if best:
            used.add(best[1])
            matched.append((e[2], gt[best[1]][2]))
    res = {"weather": ann["weather"], "frames": len(frames), "line": [list(map(float, line[0])), list(map(float, line[1]))],
           "true": dict(Counter(g[2] for g in gt)), "counted": dict(Counter(e[2] for e in events)),
           "true_total": len(gt), "counted_total": len(events),
           "event_precision": len(matched) / max(len(events), 1), "event_recall": len(matched) / max(len(gt), 1),
           "class_acc_matched": float(np.mean([p == t for p, t in matched])) if matched else None,
           "matched_pairs": [list(m) for m in matched],
           "det_precision": det_tp / max(det_tp + det_fp, 1), "det_recall": det_tp / max(det_tp + det_fn, 1)}
    if snap is not None:
        img, boxes, k = snap
        for o in ann["frames"].get(k, []):
            x, y, w, h = map(int, o["box"])
            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 1)
        for x, y, w, h in boxes:
            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 0, 255), 2)
        cv2.line(img, tuple(map(int, line[0])), tuple(map(int, line[1])), (0, 255, 255), 2)
        cv2.putText(img, f"{frames_dir.name} ({ann['weather']}): counted {len(events)}, true {len(gt)}", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imwrite(str(out_dir / f"frame_{frames_dir.name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return res


def count(a):
    from get_data import parse_xml
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    clf = CropClassifier(a.model) if a.model else None
    results = {}
    for seq, weather in COUNT_VIDEOS.items():
        ann = parse_xml(Path(a.data) / "xml" / f"{seq}.xml")
        r = count_video(Path(a.data) / "videos" / seq, ann, clf, out, save_frame=True, detector=a.detector,
                        stride=a.stride)
        results[seq] = r
        print(f"{seq} {weather}: true {r['true_total']} counted {r['counted_total']}  events P {r['event_precision']:.2f} "
              f"R {r['event_recall']:.2f}  class acc {r['class_acc_matched']}  det P {r['det_precision']:.2f} R {r['det_recall']:.2f}",
              flush=True)
        json.dump(results, open(out / "counting.json", "w"), indent=1)
    md = [f"| video | weather | true vehicles | counted | count error | crossing precision | crossing recall | class accuracy (matched) | {a.detector} box precision / recall |",
          "|---|---|---|---|---|---|---|---|---|"]
    for seq, r in results.items():
        err = (r["counted_total"] - r["true_total"]) / max(r["true_total"], 1)
        ca = f"{r['class_acc_matched']:.0%}" if r["class_acc_matched"] is not None else "-"
        md.append(f"| {seq} | {r['weather']} | {r['true_total']} | {r['counted_total']} | {err:+.0%} | {r['event_precision']:.0%} | "
                  f"{r['event_recall']:.0%} | {ca} | {r['det_precision']:.0%} / {r['det_recall']:.0%} |")
    T = sum(r["true_total"] for r in results.values())
    C = sum(r["counted_total"] for r in results.values())
    pairs = [p for r in results.values() for p in r["matched_pairs"]]
    md.append(f"| **all** | | {T} | {C} | {(C - T) / T:+.0%} | "
              f"{sum(len(r['matched_pairs']) for r in results.values()) / max(C, 1):.0%} | "
              f"{sum(len(r['matched_pairs']) for r in results.values()) / max(T, 1):.0%} | "
              f"{np.mean([p == t for p, t in pairs]):.0%} | |")
    cm = Counter((t, p) for p, t in pairs)
    md += ["", "Per-class tallies over the 8 videos (true / counted):", "",
           "| class | true | counted |", "|---|---|---|"]
    for c in CLASSES:
        md.append(f"| {c} | {sum(r['true'].get(c, 0) for r in results.values())} | {sum(r['counted'].get(c, 0) for r in results.values())} |")
    md += ["", "Class confusion of matched crossings (rows true, columns predicted):", "",
           "| true \\ predicted | " + " | ".join(CLASSES) + " |", "|---|" + "---|" * len(CLASSES)]
    for t in CLASSES:
        md.append(f"| {t} | " + " | ".join(str(cm[(t, p)]) for p in CLASSES) + " |")
    (out / "counting.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["train", "count"])
    ap.add_argument("--data", default=str(HERE / "data" / "detrac"))
    ap.add_argument("--model")
    ap.add_argument("--max-cars", type=int, default=6000)
    ap.add_argument("--fine-tune-epochs", type=int, default=2)
    ap.add_argument("--detector", choices=["mog2", "coco"], default="mog2",
                    help="count mode: MOG2 blobs, or a pretrained COCO Faster R-CNN (car/bus/truck)")
    ap.add_argument("--stride", type=int, default=2, help="coco detector: run on every n-th frame")
    ap.add_argument("-o", "--out", default=str(HERE / "runs" / "detrac_cls"))
    a = ap.parse_args(argv)
    train(a) if a.mode == "train" else count(a)


if __name__ == "__main__":
    main()
