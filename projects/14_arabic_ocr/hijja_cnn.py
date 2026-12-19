"""Train a from-scratch CNN on Hijja letters (32x32), the fast and strong baseline.

    python hijja_cnn.py data/split.csv -o runs/hijja_cnn --epochs 30

ImageNet backbones see 224x224 photos; a 32x32 grey letter is a different
world, and an upscaled ResNet-18 learns it slowly on a CPU. A small VGG-style
CNN trained from scratch on the letters themselves is the usual choice for
handwritten characters (the Hijja paper uses one too).

Same split as train.py (data/split.csv), same input pipeline as the rest of
the project (`dl.transforms(32, train=False, grayscale=True)`: resize to 36 and
centre-crop 32), so the checkpoint plugs into reader.py / wordbench.py
(`--model runs/hijja_cnn/model.pt`). Training augmentation: small random
rotation, scale, shift and shear (never flips: a mirrored letter is another
letter), and random erasing of a small patch.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # this folder, for cvcommon/

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cvcommon import dl
from cvcommon.transfer import read_split


def load_split(csv_path, img_size=32):
    from PIL import Image
    rows = read_split(csv_path)
    classes = sorted({r["label"] for r in rows})
    tf = dl.transforms(img_size, False, grayscale=True)
    out = {}
    for s in ("train", "val", "test"):
        rs = [r for r in rows if r["split"] == s]
        X = torch.stack([tf(Image.open(r["path"])) for r in rs])
        y = torch.tensor([classes.index(r["label"]) for r in rs])
        out[s] = (X, y)
    return out, classes


def augment(x):
    n = len(x)
    ang = (torch.rand(n) - 0.5) * 2 * np.radians(12)
    sc = 1 + (torch.rand(n) - 0.5) * 0.25
    sh = (torch.rand(n) - 0.5) * 0.3
    tx, ty = (torch.rand(n) - 0.5) * 0.2, (torch.rand(n) - 0.5) * 0.2
    c, s = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([c, -s + sh, tx], 1), torch.stack([s, c, ty], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    bg = x.flatten(1).median(1).values.view(n, 1, 1, 1)          # paper level of each image
    x = F.grid_sample(x - bg, grid, align_corners=False, padding_mode="zeros") + bg
    # random erasing (8x8) on half the batch
    m = torch.rand(n) < 0.5
    i, j = torch.randint(0, 24, (2,))
    x[m, :, i:i + 8, j:j + 8] = bg[m]
    return x


def evaluate(model, X, bs=1024):
    model.eval()
    with torch.no_grad():
        return torch.cat([torch.softmax(model(X[b:b + bs]), 1) for b in range(0, len(X), bs)])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", nargs="?", default="data/split.csv")
    ap.add_argument("-o", "--out", default="runs/hijja_cnn")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--width", type=int, default=64)
    a = ap.parse_args(argv)
    dl.seed_everything(0)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    D, classes = load_split(a.data)
    Xtr, ytr = D["train"]
    print(f"loaded {len(Xtr)} train / {len(D['val'][0])} val / {len(D['test'][0])} test in {time.time() - t0:.0f}s", flush=True)
    model = dl.SmallCNN(len(classes), in_chans=1, width=a.width)
    opt = torch.optim.AdamW(model.parameters(), 2e-3, weight_decay=5e-4)
    steps = a.epochs * ((len(Xtr) + 127) // 128)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps)
    hist = {"epoch": [], "train_loss": [], "val_acc": []}
    best, best_state = -1, None
    for ep in range(a.epochs):
        model.train()
        perm = torch.randperm(len(Xtr))
        t1, tot = time.time(), 0.0
        for b in range(0, len(perm), 128):
            j = perm[b:b + 128]
            loss = F.cross_entropy(model(augment(Xtr[j])), ytr[j], label_smoothing=0.1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss) * len(j)
        va = float((evaluate(model, D["val"][0]).argmax(1) == D["val"][1]).float().mean())
        hist["epoch"].append(ep + 1)
        hist["train_loss"].append(tot / len(Xtr))
        hist["val_acc"].append(va)
        print(f"epoch {ep + 1}: loss {tot / len(Xtr):.3f} val acc {va:.4f} ({time.time() - t1:.0f}s)", flush=True)
        if va > best:
            best, best_state = va, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    p = evaluate(model, D["test"][0])
    y = D["test"][1].numpy()
    rep = dl.classification_report(y, p.numpy(), classes)
    rep.update({"arch": "smallcnn", "width": a.width, "img_size": 32, "epochs": a.epochs, "best_val_acc": best,
                "train_minutes": round((time.time() - t0) / 60, 1)})
    dl.save_checkpoint(out / "model.pt", model, "smallcnn", classes, 32, grayscale=True,
                       extra={"width": a.width})
    dl.save_json(rep, out / "report.json")
    dl.save_json(hist, out / "history.json")
    dl.plot_confusion(rep["confusion_matrix"], classes, out / "confusion_matrix.png", title="Hijja test set, from-scratch CNN")
    np.save(out / "test_probs.npy", p.numpy())
    print(f"TEST accuracy {rep['accuracy']:.4f} | balanced {rep['balanced_accuracy']:.4f} | macro-F1 {rep['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
