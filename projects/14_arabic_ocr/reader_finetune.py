"""Fine-tune the letter CNN on letters as the reader sees them.

    python reader_finetune.py --model runs/hijja_cnn/model.pt -o runs/hijja_reader

The reader does not give the CNN the original 32x32 Hijja image: it finds the
letter on the page (binarise, connected components, column grouping) and
cuts a square crop around the ink (segment.py). Hijja letters fill only about
40% of their image, so the reader's crops look different from the training
images, and letter accuracy drops from 90% to about 79% inside the reader.

Here every Hijja train/val/test letter is put on a blank page at a random
height (as wordbench.py does), cut out again by ``segment(method="columns",
grey_crops=True, pad_frac=0.7)``, and the CNN is fine-tuned for a few epochs
on those crops (same train/val/test split, same augmentation).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # this folder, for cvcommon/

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from cvcommon import dl
from cvcommon.transfer import read_split
from hijja_cnn import augment, evaluate
from segment import segment
from wordbench import CROP, ink_crop


def reader_view(gray: np.ndarray, rng) -> np.ndarray:
    """A letter image -> the crop the reader would cut from a page (dark ink on white)."""
    c = ink_crop(gray)
    s = 48 * rng.uniform(0.75, 1.0) / max(c.shape)
    c = cv2.resize(c, (max(3, int(c.shape[1] * s)), max(3, int(c.shape[0] * s))), interpolation=cv2.INTER_AREA)
    page = np.full((c.shape[0] + 40, c.shape[1] + 40), 255, np.uint8)
    page[20:20 + c.shape[0], 20:20 + c.shape[1]] = c
    gl = segment(page, **CROP)
    if not gl:
        return np.full((32, 32), 255, np.uint8)
    if len(gl) > 1:   # the letter fell apart: keep the largest piece, as the reader would see it
        gl = [max(gl, key=lambda g: g.w * g.h)]
    return 255 - gl[0].crop


def load(csv_path, seed=0):
    rng = np.random.default_rng(seed)
    rows = read_split(csv_path)
    classes = sorted({r["label"] for r in rows})
    out = {}
    for s in ("train", "val", "test"):
        rs = [r for r in rows if r["split"] == s]
        X = torch.cat([dl.bgr_to_tensor(reader_view(cv2.imread(r["path"], cv2.IMREAD_GRAYSCALE), rng), 32, grayscale=True)
                       for r in rs])
        out[s] = (X, torch.tensor([classes.index(r["label"]) for r in rs]))
    return out, classes


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="runs/hijja_cnn/model.pt")
    ap.add_argument("--data", default="data/split.csv")
    ap.add_argument("-o", "--out", default="runs/hijja_reader")
    ap.add_argument("--epochs", type=int, default=5)
    a = ap.parse_args(argv)
    dl.seed_everything(0)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    model, meta = dl.load_checkpoint(a.model)
    D, classes = load(a.data)
    assert classes == meta["class_names"]
    Xtr, ytr = D["train"]
    before = float((evaluate(model, D["test"][0]).argmax(1) == D["test"][1]).float().mean())
    print(f"reader-view crops ready in {time.time() - t0:.0f}s; test accuracy before fine-tuning {before:.4f}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=5e-4)
    steps = a.epochs * ((len(Xtr) + 127) // 128)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps)
    best, best_state = -1, None
    for ep in range(a.epochs):
        model.train()
        perm = torch.randperm(len(Xtr))
        for b in range(0, len(perm), 128):
            j = perm[b:b + 128]
            loss = F.cross_entropy(model(augment(Xtr[j])), ytr[j], label_smoothing=0.1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        va = float((evaluate(model, D["val"][0]).argmax(1) == D["val"][1]).float().mean())
        print(f"epoch {ep + 1}: val acc {va:.4f}", flush=True)
        if va > best:
            best, best_state = va, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    p = evaluate(model, D["test"][0])
    rep = dl.classification_report(D["test"][1].numpy(), p.numpy(), classes)
    rep.update({"test_accuracy_before_finetune": before, "epochs": a.epochs, "best_val_acc": best,
                "train_minutes": round((time.time() - t0) / 60, 1)})
    dl.save_checkpoint(out / "model.pt", model, "smallcnn", classes, 32, grayscale=True, extra=meta.get("extra", {"width": 64}))
    dl.save_json(rep, out / "report.json")
    print(f"TEST accuracy on reader-view crops: before {before:.4f} -> after {rep['accuracy']:.4f}")


if __name__ == "__main__":
    main()
