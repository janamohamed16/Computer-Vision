"""Transfer learning that is practical on a CPU.

Stage 1 (the Week 12 recipe, "frozen pretrained backbone + new head"):
    the backbone is frozen, so its features never change. We run every image
    through it ONCE, cache the feature vectors and train the new head on the
    cache. That is mathematically the same model as training the head inside
    the network, but 20-50x faster because the backbone is not re-run each epoch.

Stage 2 (optional fine-tuning): unfreeze the last block(s), train end to end
    with augmentation at a small learning rate, keep the epoch with the best
    validation score.

Data come from a split CSV (``path,label,split`` and any extra columns) so
the same train/val/test split is used by every model in a project.
"""
from __future__ import annotations

import copy
import csv
import time
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from . import dl


# ------------------------------------------------------------------ data
def read_split(csv_path: str | Path) -> list[dict]:
    """Rows of a split CSV; ``path`` is made absolute relative to the CSV."""
    csv_path = Path(csv_path)
    rows = list(csv.DictReader(open(csv_path, newline="", encoding="utf-8")))
    for r in rows:
        p = Path(r["path"])
        r["path"] = str(p if p.is_absolute() else (csv_path.parent / p))
    return rows


def write_split(rows: Sequence[dict], csv_path: str | Path, root: str | Path | None = None) -> None:
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0].keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        for r in rows:
            r = dict(r)
            if root is not None:
                r["path"] = str(Path(r["path"]).resolve().relative_to(Path(root).resolve()))
            w.writerow(r)


def group_split(items: Sequence[tuple[str, str, str]], fracs=(0.7, 0.15, 0.15), seed: int = 0):
    """Split (path, label, group) items so that no group (e.g. one physical leaf
    photographed several times, one patient, one video) is in two splits.
    Stratified per label. Returns a list of dicts with a ``split`` column."""
    rng = np.random.default_rng(seed)
    by_label: dict[str, dict[str, list[str]]] = {}
    for path, label, group in items:
        by_label.setdefault(label, {}).setdefault(group, []).append(path)
    rows = []
    for label in sorted(by_label):
        groups = list(by_label[label].items())
        rng.shuffle(groups)
        n = sum(len(v) for _, v in groups)
        acc = 0
        for g, paths in groups:
            f = acc / n
            split = "train" if f < fracs[0] else "val" if f < fracs[0] + fracs[1] else "test"
            for p in paths:
                rows.append({"path": p, "label": label, "group": g, "split": split})
            acc += len(paths)
    return rows


class CsvImages(Dataset):
    def __init__(self, rows: Sequence[dict], class_names: Sequence[str], transform, grayscale=False):
        self.rows, self.tf, self.gray = list(rows), transform, grayscale
        self.idx = {c: i for i, c in enumerate(class_names)}
        self.targets = [self.idx[r["label"]] for r in self.rows]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        im = Image.open(self.rows[i]["path"])
        im = im.convert("L" if self.gray else "RGB")
        return self.tf(im), self.targets[i]


def loaders(rows, class_names, img_size=224, batch_size=32, grayscale=False, hflip=True,
            balance=False, workers=3):
    """train (augmented), train_eval (no augmentation), val, test loaders."""
    tf_tr = dl.transforms(img_size, True, grayscale, hflip)
    tf_ev = dl.transforms(img_size, False, grayscale)
    split = {s: [r for r in rows if r["split"] == s] for s in ("train", "val", "test")}
    ds_tr = CsvImages(split["train"], class_names, tf_tr, grayscale)
    sampler = None
    if balance:
        t = np.asarray(ds_tr.targets)
        w = 1.0 / np.bincount(t, minlength=len(class_names)).clip(min=1)
        sampler = WeightedRandomSampler(torch.as_tensor(w[t], dtype=torch.double), len(t))
    kw = dict(batch_size=batch_size, num_workers=workers, persistent_workers=workers > 0)
    out = {"train": DataLoader(ds_tr, shuffle=sampler is None, sampler=sampler, **kw)}
    for s, rs in (("train_eval", split["train"]), ("val", split["val"]), ("test", split["test"])):
        out[s] = DataLoader(CsvImages(rs, class_names, tf_ev, grayscale), shuffle=False, **kw)
    return out


# ------------------------------------------------------------------ stage 1
def _head(model: nn.Module) -> nn.Linear:
    return model.fc if model.head_name == "fc" else model.classifier[-1]


def _set_head(model: nn.Module, head: nn.Module) -> None:
    if model.head_name == "fc":
        model.fc = head
    else:
        model.classifier[-1] = head


@torch.no_grad()
def extract_features(model: nn.Module, loader, log=print) -> tuple[torch.Tensor, torch.Tensor]:
    head = _head(model)
    _set_head(model, nn.Identity())
    model.eval()
    xs, ys, t0 = [], [], time.time()
    for i, (x, y) in enumerate(loader):
        xs.append(model(x))
        ys.append(y)
        if i % 50 == 0:
            log(f"  features {sum(len(a) for a in xs)}/{len(loader.dataset)}  ({time.time() - t0:.0f}s)")
    _set_head(model, head)
    return torch.cat(xs), torch.cat(ys)


def fit_head(head: nn.Linear, Xtr, ytr, Xva, yva, epochs=60, lr=1e-3, weight=None,
             batch_size=256, log=print) -> dict:
    """Train only the new linear head on cached features; keep the best epoch
    by validation balanced accuracy. Returns the training history."""
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    loss_fn = nn.CrossEntropyLoss(weight=weight)
    hist = {"train_loss": [], "val_loss": [], "val_acc": [], "val_bal_acc": []}
    best, best_state = -1.0, None
    g = torch.Generator().manual_seed(0)
    for ep in range(epochs):
        head.train()
        perm = torch.randperm(len(Xtr), generator=g)
        tl = 0.0
        for i in range(0, len(perm), batch_size):
            b = perm[i:i + batch_size]
            loss = loss_fn(head(Xtr[b]), ytr[b])
            opt.zero_grad(); loss.backward(); opt.step()
            tl += loss.item() * len(b)
        sched.step()
        head.eval()
        with torch.no_grad():
            out = head(Xva)
            vl = loss_fn(out, yva).item()
        p = out.argmax(1).numpy(); y = yva.numpy()
        acc, bacc = float((p == y).mean()), dl.balanced_accuracy(y, p)
        for k, v in zip(hist, (tl / len(Xtr), vl, acc, bacc)):
            hist[k].append(v)
        if bacc > best:
            best, best_state = bacc, copy.deepcopy(head.state_dict())
        if ep % 10 == 9 or ep == epochs - 1:
            log(f"  head epoch {ep + 1:3d}  train_loss {tl / len(Xtr):.4f}  val_loss {vl:.4f}  "
                f"val_acc {acc:.3f}  val_bal_acc {bacc:.3f}")
    head.load_state_dict(best_state)
    return hist


# ------------------------------------------------------------------ stage 2
def unfreeze_last(model: nn.Module, arch: str, n_blocks: int = 1) -> None:
    """Unfreeze the last ``n_blocks`` stages of the backbone (plus the head)."""
    if arch.startswith("resnet"):
        blocks = [model.layer4, model.layer3, model.layer2][:n_blocks]
    else:
        blocks = list(model.features.children())[::-1][:n_blocks]
    for b in blocks:
        for p in b.parameters():
            p.requires_grad = True
    for p in _head(model).parameters():
        p.requires_grad = True


def fine_tune(model, train_loader, val_loader, epochs=3, lr=1e-4, weight=None, log=print) -> dict:
    hist = {"train_loss": [], "val_loss": [], "val_acc": [], "val_bal_acc": []}
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(1, epochs))
    loss_fn = nn.CrossEntropyLoss(weight=weight)
    best, best_state = -1.0, copy.deepcopy(model.state_dict())
    # score before fine-tuning, so fine-tuning can never make the result worse
    vl, y, p = dl._run_epoch(model, val_loader, loss_fn, None, torch.device("cpu"))
    best = dl.balanced_accuracy(y, p)
    log(f"  before fine-tuning: val_bal_acc {best:.3f}")
    for ep in range(epochs):
        t0 = time.time()
        tl, _, _ = dl._run_epoch(model, train_loader, loss_fn, opt, torch.device("cpu"))
        vl, y, p = dl._run_epoch(model, val_loader, loss_fn, None, torch.device("cpu"))
        sched.step()
        acc, bacc = float((y == p).mean()), dl.balanced_accuracy(y, p)
        for k, v in zip(hist, (tl, vl, acc, bacc)):
            hist[k].append(v)
        log(f"  fine-tune epoch {ep + 1}  train_loss {tl:.4f}  val_loss {vl:.4f}  val_acc {acc:.3f}  "
            f"val_bal_acc {bacc:.3f}  ({time.time() - t0:.0f}s)")
        if bacc > best:
            best, best_state = bacc, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return hist


def plot_curves(hist: dict, path: str | Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ax[0].plot(hist["train_loss"], label="train"); ax[0].plot(hist["val_loss"], label="val")
    ax[0].set_title("loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(hist["val_acc"], label="val accuracy"); ax[1].plot(hist["val_bal_acc"], label="val balanced acc.")
    ax[1].set_title("validation"); ax[1].set_xlabel("epoch"); ax[1].legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ------------------------------------------------------------------ recipe
def run(rows, class_names, out_dir, arch="resnet18", img_size=224, head_epochs=60,
        fine_tune_epochs=0, unfreeze_blocks=1, balance="none", grayscale=False, hflip=True,
        batch_size=32, seed=0, log: Callable[[str], None] = print) -> tuple[nn.Module, dict]:
    """Frozen-backbone head (cached features) -> optional fine-tuning -> test.

    ``balance``: "none" or "loss" (class-weighted cross-entropy; also used
    for the fine-tuning stage) or "sampler" (fine-tuning stage only).
    Saves model.pt, report.json (TEST split), confusion_matrix.png and
    curves into ``out_dir``. Returns (model, report).
    """
    dl.seed_everything(seed)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    L = loaders(rows, class_names, img_size, batch_size, grayscale, hflip, balance == "sampler")
    n = {s: len(L[s].dataset) for s in ("train", "val", "test")}
    log(f"{arch}: train {n['train']} | val {n['val']} | test {n['test']} | classes {len(class_names)}")
    model = dl.build_model(arch, len(class_names), True, True, in_chans=1 if grayscale else 3)
    t0 = time.time()
    Xtr, ytr = extract_features(model, L["train_eval"], log)
    Xva, yva = extract_features(model, L["val"], log)
    weight = dl.class_weights(ytr.tolist(), len(class_names)) if balance == "loss" else None
    hist = fit_head(_head(model), Xtr, ytr, Xva, yva, head_epochs, weight=weight, log=log)
    plot_curves(hist, out / "curves_head.png", f"{arch}: frozen backbone, new head")
    t_head = time.time() - t0
    frozen_rep = None
    if fine_tune_epochs:
        # report the frozen-backbone model on TEST too, before it changes
        y, p = dl.predict_proba(model, L["test"])
        frozen_rep = dl.classification_report(y, p, class_names)
        unfreeze_last(model, arch, unfreeze_blocks)
        hft = fine_tune(model, L["train"], L["val"], fine_tune_epochs, weight=weight, log=log)
        plot_curves(hft, out / "curves_finetune.png", f"{arch}: fine-tuning last {unfreeze_blocks} block(s)")
    y, p = dl.predict_proba(model, L["test"])
    rep = dl.classification_report(y, p, class_names)
    rep.update({"arch": arch, "img_size": img_size, "head_epochs": head_epochs,
                "fine_tune_epochs": fine_tune_epochs, "unfreeze_blocks": unfreeze_blocks,
                "balance": balance, "split_sizes": n, "train_minutes": round((time.time() - t0) / 60, 1),
                "head_minutes": round(t_head / 60, 1)})
    if frozen_rep is not None:
        rep["frozen_backbone_test"] = {k: frozen_rep[k] for k in ("accuracy", "balanced_accuracy", "macro_f1")}
    for p_ in model.parameters():
        p_.requires_grad = False
    dl.save_checkpoint(out / "model.pt", model, arch, list(class_names), img_size, grayscale)
    dl.save_json(rep, out / "report.json")
    dl.plot_confusion(rep["confusion_matrix"], class_names, out / "confusion_matrix.png",
                      title=f"{arch} - test set")
    np.save(out / "test_probs.npy", p)
    log(f"TEST accuracy {rep['accuracy']:.4f} | balanced {rep['balanced_accuracy']:.4f} | "
        f"macro-F1 {rep['macro_f1']:.4f}")
    return model, rep
