"""Learned document detector: a small segmentation network + quad fitting.

    python segnet.py cv  -o runs/segnet        # 5-fold group cross-validation on data/midv
    python segnet.py fit -o outputs            # final model on every photo -> outputs/segnet.pt

The classical corner finders (benchmark.py) fail on real phone photos with
hands, glare and clutter. This model is an LR-ASPP MobileNetV3-Large
(ImageNet-pretrained backbone, torchvision) fine-tuned to output a
document-vs-background mask at 256x448. The quad is then fitted to the mask:
largest blob -> 4 sides by polygon simplification -> a least-squares line per
side -> corners from line intersections -> sub-pixel refinement in the
full-size photo. Line fitting lets the corners fall outside the frame, which
is how the model handles documents that are partly out of the picture.

Cross-validation groups photos so that no document type (MIDV-2020) and no
recording clip (MIDV-500 condition + phone) is in both train and test; every
photo gets one out-of-fold prediction, so the numbers are directly comparable
with the classical methods on the same 573 photos.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # this folder, for cvcommon/

import cv2
import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
W, H = 256, 448                      # network input (portrait, ~9:16 like the photos)
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def build_model(pretrained: bool = True) -> torch.nn.Module:
    from torchvision.models import MobileNet_V3_Large_Weights
    from torchvision.models.segmentation import lraspp_mobilenet_v3_large
    return lraspp_mobilenet_v3_large(
        weights=None, num_classes=1,
        weights_backbone=MobileNet_V3_Large_Weights.IMAGENET1K_V1 if pretrained else None)


def to_tensor(img_rgb: np.ndarray) -> torch.Tensor:
    x = (img_rgb.astype(np.float32) / 255 - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1).copy())


def load_items(root: Path) -> list[dict]:
    items = json.load(open(root / "annotations.json"))
    for it in items:
        name = Path(it["path"]).stem
        it["group"] = f"2020/{it['doc']}" if it["set"] == "MIDV-2020" else f"500/{name[:2]}"
    return items


def cache(root: Path, items: list[dict]):
    """Resize every photo and its mask once to the network size."""
    imgs, masks = [], []
    for it in items:
        im = cv2.imread(str(root / it["path"]))
        h, w = im.shape[:2]
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [np.round(np.array(it["quad"])).astype(np.int32)], 1)
        imgs.append(cv2.cvtColor(cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
        masks.append(cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST))
    return np.stack(imgs), np.stack(masks)


def augment(img: np.ndarray, mask: np.ndarray, rng: random.Random):
    # random similarity transform (scale, small rotation, shift), so the
    # model sees documents at many sizes and partly out of frame
    s = rng.uniform(0.6, 1.3)
    ang = rng.uniform(-25, 25)
    M = cv2.getRotationMatrix2D((W / 2, H / 2), ang, s)
    M[:, 2] += (rng.uniform(-0.2, 0.2) * W, rng.uniform(-0.2, 0.2) * H)
    border = cv2.BORDER_REFLECT_101 if rng.random() < 0.5 else cv2.BORDER_CONSTANT
    img = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=border)
    mask = cv2.warpAffine(mask, M, (W, H), flags=cv2.INTER_NEAREST, borderMode=border)
    if rng.random() < 0.5:
        img, mask = img[:, ::-1], mask[:, ::-1]
    # photometric: brightness / contrast / colour cast / blur / noise
    img = img.astype(np.float32)
    img = img * rng.uniform(0.5, 1.4) + rng.uniform(-40, 40)
    img = img * np.array([rng.uniform(0.85, 1.15) for _ in range(3)], np.float32)
    if rng.random() < 0.3:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.5, 2.0))
    if rng.random() < 0.3:
        img = img + np.random.default_rng(rng.randrange(1 << 30)).normal(0, rng.uniform(2, 10), img.shape)
    return np.clip(img, 0, 255).astype(np.uint8), np.ascontiguousarray(mask)


def dice_bce(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, target)
    p = torch.sigmoid(logits)
    inter = (p * target).sum((1, 2, 3))
    dice = 1 - (2 * inter + 1) / (p.sum((1, 2, 3)) + target.sum((1, 2, 3)) + 1)
    return bce + dice.mean()


def train(imgs: np.ndarray, masks: np.ndarray, epochs: int = 30, batch: int = 8, seed: int = 0,
          log=print) -> torch.nn.Module:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = build_model()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    steps = epochs * ((len(imgs) + batch - 1) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=steps, pct_start=0.1)
    idx = list(range(len(imgs)))
    for ep in range(epochs):
        model.train()
        rng.shuffle(idx)
        tot, t0 = 0.0, time.time()
        for b in range(0, len(idx), batch):
            xs, ys = [], []
            for i in idx[b:b + batch]:
                im, m = augment(imgs[i], masks[i], rng)
                xs.append(to_tensor(im))
                ys.append(torch.from_numpy(m[None].astype(np.float32)))
            x, y = torch.stack(xs), torch.stack(ys)
            loss = dice_bce(model(x)["out"], y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(xs)
        log(f"    epoch {ep + 1:2d}/{epochs}  loss {tot / len(idx):.4f}  ({time.time() - t0:.0f}s)")
    return model.eval()


@torch.no_grad()
def predict_mask(model: torch.nn.Module, img_bgr: np.ndarray) -> np.ndarray:
    """Document probability map at network resolution (H x W, float32)."""
    small = cv2.cvtColor(cv2.resize(img_bgr, (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    return torch.sigmoid(model(to_tensor(small)[None])["out"])[0, 0].numpy()


def _intersect(l1, l2):
    (vx1, vy1, x1, y1), (vx2, vy2, x2, y2) = l1, l2
    A = np.array([[vx1, -vx2], [vy1, -vy2]])
    if abs(np.linalg.det(A)) < 1e-6:
        return None
    t = np.linalg.solve(A, np.array([x2 - x1, y2 - y1]))
    return np.array([x1 + t[0] * vx1, y1 + t[0] * vy1])


def quad_from_mask(prob: np.ndarray, thr: float = 0.5) -> np.ndarray | None:
    """Fit 4 corners (in mask pixel coordinates) to the largest blob."""
    m = (prob > thr).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[k, cv2.CC_STAT_AREA] < 0.01 * m.size:
        return None
    blob = (lab == k).astype(np.uint8)
    cnts, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cnts, key=cv2.contourArea)
    hull = cv2.convexHull(c)
    peri = cv2.arcLength(hull, True)
    approx = None
    for eps in np.linspace(0.01, 0.15, 29):
        a = cv2.approxPolyDP(hull, eps * peri, True)
        if len(a) == 4:
            approx = a.reshape(4, 2).astype(np.float32)
            break
        if len(a) < 4:
            break
    if approx is None:
        return cv2.boxPoints(cv2.minAreaRect(c)).astype(np.float32)
    # refine: least-squares line through the contour points of each side
    pts = c.reshape(-1, 2).astype(np.float32)
    lines = []
    for i in range(4):
        p, q = approx[i], approx[(i + 1) % 4]
        d = q - p
        L = np.linalg.norm(d) + 1e-6
        t = ((pts - p) @ d) / L ** 2
        dist = np.abs(d[0] * (pts[:, 1] - p[1]) - d[1] * (pts[:, 0] - p[0])) / L
        sel = pts[(t > 0.1) & (t < 0.9) & (dist < max(2.0, 0.03 * L))]
        # points on the image border are not document edges (partly-outside docs)
        h, w = prob.shape
        sel = sel[(sel[:, 0] > 1) & (sel[:, 0] < w - 2) & (sel[:, 1] > 1) & (sel[:, 1] < h - 2)]
        lines.append(cv2.fitLine(sel, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel() if len(sel) >= 5
                     else np.array([d[0] / L, d[1] / L, p[0], p[1]]))
    out = []
    for i in range(4):
        x = _intersect(lines[i - 1], lines[i])
        out.append(approx[i] if x is None or np.linalg.norm(x - approx[i]) > 0.15 * max(prob.shape) else x)
    return np.array(out, np.float32)


def detect(model: torch.nn.Module, img_bgr: np.ndarray, refine: bool = True) -> np.ndarray | None:
    """Corners in full-image pixel coordinates (unordered quad), or None."""
    q = quad_from_mask(predict_mask(model, img_bgr))
    if q is None:
        return None
    h, w = img_bgr.shape[:2]
    q = q * np.array([w / W, h / H], np.float32)
    if refine:
        from cvcommon.docquad import refine_corners
        inside = (q[:, 0] >= 0) & (q[:, 0] < w) & (q[:, 1] >= 0) & (q[:, 1] < h)
        r = refine_corners(img_bgr, q)
        q = np.where(inside[:, None], r, q)
    return q.astype(np.float32)


def load(path: str | Path) -> torch.nn.Module:
    m = build_model(pretrained=False)
    sd = torch.load(path, map_location="cpu", weights_only=True)
    m.load_state_dict({k: v.float() for k, v in sd.items()})
    return m.eval()


def save(model: torch.nn.Module, path: Path):
    torch.save({k: (v.half() if v.is_floating_point() else v) for k, v in model.state_dict().items()}, path)


def group_folds(items: list[dict], k: int, seed: int = 0) -> list[int]:
    groups = sorted({it["group"] for it in items})
    random.Random(seed).shuffle(groups)
    # greedy balance: biggest groups first into the currently smallest fold
    size = {g: sum(it["group"] == g for it in items) for g in groups}
    load_, gfold = [0] * k, {}
    for g in sorted(groups, key=lambda g: -size[g]):
        f = int(np.argmin(load_))
        gfold[g] = f
        load_[f] += size[g]
    return [gfold[it["group"]] for it in items]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["cv", "fit"])
    ap.add_argument("--data", default=str(HERE / "data" / "midv"))
    ap.add_argument("-o", "--out", default=str(HERE / "runs" / "segnet"))
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=30)
    a = ap.parse_args(argv)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    root, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    items = load_items(root)
    imgs, masks = cache(root, items)
    print(f"{len(items)} photos, {len({it['group'] for it in items})} groups", flush=True)
    if a.mode == "fit":
        model = train(imgs, masks, a.epochs, log=lambda s: print(s, flush=True))
        save(model, out / "segnet.pt")
        print("saved", out / "segnet.pt")
        return
    folds = group_folds(items, a.folds)
    preds = {}
    for f in range(a.folds):
        tr = [i for i in range(len(items)) if folds[i] != f]
        te = [i for i in range(len(items)) if folds[i] == f]
        print(f"fold {f + 1}/{a.folds}: train {len(tr)}  test {len(te)}", flush=True)
        model = train(imgs[tr], masks[tr], a.epochs, seed=f, log=lambda s: print(s, flush=True))
        for i in te:
            img = cv2.imread(str(root / items[i]["path"]))
            t0 = time.time()
            q = detect(model, img)
            preds[items[i]["path"]] = {"quad": None if q is None else q.tolist(), "fold": f,
                                       "ms": 1000 * (time.time() - t0)}
        json.dump(preds, open(out / "oof_quads.json", "w"))
    print("wrote", out / "oof_quads.json")


if __name__ == "__main__":
    main()
