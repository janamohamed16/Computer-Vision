"""Transfer-learning toolkit shared by the Tier 3 projects (13-18).

Covers the Week 11-12 material in one place: frozen pretrained backbone + new
head, class-imbalance handling, confusion matrix / precision / recall, and two
interpretability methods (occlusion maps and Grad-CAM).

Everything runs on CPU; a GPU is used automatically when present.
"""
from __future__ import annotations

import copy
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset, WeightedRandomSampler

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_everything(seed: int = 0) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# --------------------------------------------------------------------- models
class SmallCNN(nn.Module):
    """A compact from-scratch CNN, used as a fast baseline and in smoke tests."""

    def __init__(self, num_classes: int, in_chans: int = 3, width: int = 32):
        super().__init__()

        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(True),
                                 nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(True),
                                 nn.MaxPool2d(2))
        self.features = nn.Sequential(block(in_chans, width), block(width, width * 2),
                                      block(width * 2, width * 4))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(width * 4, num_classes))

    def forward(self, x):
        return self.head(self.pool(self.features(x)))


ARCHS = ("smallcnn", "resnet18", "resnet34", "resnet50", "mobilenet_v3_small",
         "mobilenet_v3_large", "efficientnet_b0")


def build_model(arch: str, num_classes: int, pretrained: bool = True,
                freeze_backbone: bool = True, in_chans: int = 3) -> nn.Module:
    """Pretrained backbone with a fresh classification head.

    With ``freeze_backbone`` only the new head is trainable (the Week 12
    "frozen backbone + new head" recipe). ``unfreeze(model)`` releases it for
    optional fine-tuning later.
    """
    if arch == "smallcnn":
        return SmallCNN(num_classes, in_chans)
    import torchvision.models as tvm
    weights = "DEFAULT" if pretrained else None
    m = getattr(tvm, arch)(weights=weights)
    if freeze_backbone:
        for p in m.parameters():
            p.requires_grad = False
    if arch.startswith("resnet"):
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        head_name = "fc"
    else:  # mobilenet / efficientnet: classifier is a Sequential ending in Linear
        last = m.classifier[-1]
        m.classifier[-1] = nn.Linear(last.in_features, num_classes)
        head_name = "classifier"
    if in_chans != 3:
        _adapt_first_conv(m, in_chans)
    m.head_name = head_name  # type: ignore[attr-defined]
    return m


def _adapt_first_conv(m: nn.Module, in_chans: int) -> None:
    for name, mod in m.named_modules():
        if isinstance(mod, nn.Conv2d):
            new = nn.Conv2d(in_chans, mod.out_channels, mod.kernel_size, mod.stride,
                            mod.padding, bias=mod.bias is not None)
            with torch.no_grad():
                new.weight.copy_(mod.weight.mean(1, keepdim=True).repeat(1, in_chans, 1, 1))
            new.weight.requires_grad = mod.weight.requires_grad   # respect freezing
            parent = m
            *path, last = name.split(".")
            for p in path:
                parent = getattr(parent, p)
            setattr(parent, last, new)
            return


def unfreeze(model: nn.Module) -> None:
    for p in model.parameters():
        p.requires_grad = True


def last_conv_layer(model: nn.Module) -> nn.Module:
    last = None
    for mod in model.modules():
        if isinstance(mod, nn.Conv2d):
            last = mod
    if last is None:
        raise ValueError("model has no Conv2d layer")
    return last


# ------------------------------------------------------------------ data
KEEP_SCALE = False   # set True when apparent size is the label (no zoom augmentation)


def transforms(img_size: int, train: bool, grayscale: bool = False, hflip: bool = True):
    """Eval: resize + centre crop. Train: random resized crop, colour jitter and
    (unless ``hflip=False``, e.g. for characters) horizontal flips."""
    import torchvision.transforms as T
    mean, std = ((0.5,), (0.5,)) if grayscale else (IMAGENET_MEAN, IMAGENET_STD)
    ops = [T.Grayscale(1)] if grayscale else [T.Lambda(lambda im: im.convert("RGB"))]
    if train:
        if KEEP_SCALE:   # the object's size is the label: shift, never zoom
            ops += [T.Resize(int(img_size * 1.14)), T.RandomCrop(img_size)]
        else:
            ops += [T.RandomResizedCrop(img_size, scale=(0.75, 1.0))]
        ops += [T.RandomHorizontalFlip()] if hflip else [T.RandomRotation(8)]
        ops += [T.ColorJitter(0.2, 0.2, 0.2)]
    else:
        ops += [T.Resize(int(img_size * 1.14)), T.CenterCrop(img_size)]
    ops += [T.ToTensor(), T.Normalize(mean, std)]
    return T.Compose(ops)


class _Transformed(Dataset):
    def __init__(self, base, indices, tf):
        self.base, self.indices, self.tf = base, list(indices), tf

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        path, y = self.base.samples[self.indices[i]]
        return self.tf(self.base.loader(path)), y

    @property
    def targets(self):
        return [self.base.targets[i] for i in self.indices]


def stratified_split(targets: Sequence[int], val_frac: float, seed: int = 0):
    rng = np.random.default_rng(seed)
    targets = np.asarray(targets)
    tr, va = [], []
    for c in np.unique(targets):
        idx = rng.permutation(np.flatnonzero(targets == c))
        k = max(1, int(round(len(idx) * val_frac))) if len(idx) > 1 else 0
        va += idx[:k].tolist()
        tr += idx[k:].tolist()
    return tr, va


def image_folder_loaders(data_dir: str | Path, img_size: int = 224, batch_size: int = 32,
                         val_frac: float = 0.2, grayscale: bool = False, balance: bool = False,
                         num_workers: int = 0, seed: int = 0, hflip: bool = True):
    """Loaders from an ImageFolder tree.

    Uses ``data_dir/train`` and ``data_dir/val`` when both exist, otherwise a
    stratified split of ``data_dir``. ``balance`` turns on a weighted sampler
    (each class drawn equally often) for imbalanced data.
    Returns (train_loader, val_loader, class_names).
    """
    from torchvision.datasets import ImageFolder
    data_dir = Path(data_dir)
    tf_tr, tf_va = transforms(img_size, True, grayscale, hflip), transforms(img_size, False, grayscale)
    if (data_dir / "train").is_dir() and (data_dir / "val").is_dir():
        tr_base, va_base = ImageFolder(data_dir / "train"), ImageFolder(data_dir / "val")
        train_ds = _Transformed(tr_base, range(len(tr_base)), tf_tr)
        val_ds = _Transformed(va_base, range(len(va_base)), tf_va)
        classes = tr_base.classes
    else:
        base = ImageFolder(data_dir)
        tr, va = stratified_split(base.targets, val_frac, seed)
        train_ds, val_ds, classes = _Transformed(base, tr, tf_tr), _Transformed(base, va, tf_va), base.classes
    sampler = None
    if balance:
        t = np.asarray(train_ds.targets)
        w = 1.0 / np.bincount(t, minlength=len(classes)).clip(min=1)
        sampler = WeightedRandomSampler(torch.as_tensor(w[t], dtype=torch.double), len(t))
    train_loader = DataLoader(train_ds, batch_size, shuffle=sampler is None, sampler=sampler,
                              num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, classes


def class_weights(targets: Sequence[int], num_classes: int) -> torch.Tensor:
    """Inverse-frequency weights for ``CrossEntropyLoss(weight=...)``."""
    counts = np.bincount(np.asarray(targets), minlength=num_classes).astype(np.float64)
    w = counts.sum() / (num_classes * counts.clip(min=1))
    return torch.as_tensor(w, dtype=torch.float32)


# ------------------------------------------------------------------ training
@dataclass
class History:
    train_loss: list = field(default_factory=list)
    val_loss: list = field(default_factory=list)
    val_acc: list = field(default_factory=list)
    val_bal_acc: list = field(default_factory=list)


def _run_epoch(model, loader, loss_fn, opt, dev):
    train = opt is not None
    model.train(train)
    tot, n, ys, ps = 0.0, 0, [], []
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(dev), y.to(dev)
            out = model(x)
            loss = loss_fn(out, y)
            if train:
                opt.zero_grad()
                loss.backward()
                opt.step()
            tot += loss.item() * len(y)
            n += len(y)
            ys.append(y.cpu())
            ps.append(out.argmax(1).cpu())
    y, p = torch.cat(ys).numpy(), torch.cat(ps).numpy()
    return tot / max(n, 1), y, p


def balanced_accuracy(y, p) -> float:
    classes = np.unique(y)
    return float(np.mean([(p[y == c] == c).mean() for c in classes])) if len(classes) else 0.0


def train(model: nn.Module, train_loader, val_loader, epochs: int = 10, lr: float = 1e-3,
          weight: torch.Tensor | None = None, fine_tune_epochs: int = 0,
          fine_tune_lr: float = 1e-4, log: Callable[[str], None] = print) -> History:
    """Train the head (and optionally fine-tune everything), keep the best model.

    "Best" is the highest validation *balanced* accuracy, which is the honest
    choice when classes are imbalanced.
    """
    dev = device()
    model.to(dev)
    loss_fn = nn.CrossEntropyLoss(weight=weight.to(dev) if weight is not None else None)
    hist, best, best_state = History(), -1.0, None

    def phase(n_epochs, lr_):
        nonlocal best, best_state
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr_, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(1, n_epochs))
        for ep in range(n_epochs):
            t0 = time.time()
            tl, _, _ = _run_epoch(model, train_loader, loss_fn, opt, dev)
            vl, y, p = _run_epoch(model, val_loader, loss_fn, None, dev)
            sched.step()
            acc, bacc = float((y == p).mean()), balanced_accuracy(y, p)
            hist.train_loss.append(tl); hist.val_loss.append(vl)
            hist.val_acc.append(acc); hist.val_bal_acc.append(bacc)
            log(f"epoch {len(hist.val_acc):3d}  train_loss {tl:.4f}  val_loss {vl:.4f}  "
                f"val_acc {acc:.3f}  val_bal_acc {bacc:.3f}  ({time.time() - t0:.1f}s)")
            if bacc > best:
                best, best_state = bacc, copy.deepcopy(model.state_dict())

    phase(epochs, lr)
    if fine_tune_epochs:
        unfreeze(model)
        phase(fine_tune_epochs, fine_tune_lr)
    if best_state is not None:
        model.load_state_dict(best_state)
    return hist


@torch.no_grad()
def predict_proba(model: nn.Module, loader) -> tuple[np.ndarray, np.ndarray]:
    dev = device()
    model.to(dev).eval()
    ys, ps = [], []
    for x, y in loader:
        ps.append(F.softmax(model(x.to(dev)), 1).cpu())
        ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()


# ------------------------------------------------------------------ metrics
def classification_report(y_true, y_prob, class_names: Sequence[str],
                          threshold: float | None = None) -> dict:
    """Accuracy, balanced accuracy, per-class P/R/F1, confusion matrix.

    For binary problems also sensitivity, specificity and ROC-AUC, using
    ``threshold`` on the positive-class probability when given.
    """
    from sklearn import metrics as M
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    labels = list(range(len(class_names)))
    if len(class_names) == 2 and threshold is not None:
        y_pred = (y_prob[:, 1] >= threshold).astype(int)
    else:
        y_pred = y_prob.argmax(1)
    p, r, f, s = M.precision_recall_fscore_support(y_true, y_pred, labels=labels, average=None,
                                                zero_division=0)
    cm = M.confusion_matrix(y_true, y_pred, labels=labels)
    rep = {
        "n": int(len(y_true)),
        "accuracy": float(M.accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(M.balanced_accuracy_score(y_true, y_pred)) if len(y_true) else 0.0,
        "macro_f1": float(np.mean(f)),
        "per_class": {n: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
                          "support": int(s[i])} for i, n in enumerate(class_names)},
        "confusion_matrix": cm.tolist(),
        "class_names": list(class_names),
    }
    if len(class_names) == 2:   # positive class = index 1
        tn, fp, fn, tp = cm.ravel()
        rep["sensitivity"] = float(tp / max(tp + fn, 1))
        rep["specificity"] = float(tn / max(tn + fp, 1))
        if len(np.unique(y_true)) == 2:
            rep["roc_auc"] = float(M.roc_auc_score(y_true, y_prob[:, 1]))
    return rep


def plot_confusion(cm, class_names, path: str | Path, title: str = "Confusion matrix") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cm = np.asarray(cm)
    norm = cm / cm.sum(1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(1.2 + 0.7 * len(class_names),) * 2)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if norm[i, j] > 0.5 else "black", fontsize=9)
    ax.set_xticks(range(len(class_names)), class_names, rotation=45, ha="right")
    ax.set_yticks(range(len(class_names)), class_names)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(title)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_history(hist: History, path: str | Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.2))
    a.plot(hist.train_loss, label="train"); a.plot(hist.val_loss, label="val"); a.set_title("loss"); a.legend()
    b.plot(hist.val_acc, label="acc"); b.plot(hist.val_bal_acc, label="balanced acc"); b.set_title("validation"); b.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ------------------------------------------------------------- checkpoints
def save_checkpoint(path: str | Path, model: nn.Module, arch: str, class_names, img_size: int,
                    grayscale: bool = False, extra: dict | None = None) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"arch": arch, "class_names": list(class_names), "img_size": img_size,
                "grayscale": grayscale, "state_dict": model.state_dict(),
                "extra": extra or {}}, path)


def load_checkpoint(path: str | Path) -> tuple[nn.Module, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = build_model(ck["arch"], len(ck["class_names"]), pretrained=False, freeze_backbone=False,
                    in_chans=1 if ck.get("grayscale") else 3)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m, ck


def bgr_to_tensor(img_bgr: np.ndarray, img_size: int, grayscale: bool = False) -> torch.Tensor:
    from PIL import Image
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB) if img_bgr.ndim == 3 else img_bgr
    return transforms(img_size, False, grayscale)(Image.fromarray(rgb)).unsqueeze(0)


@torch.no_grad()
def predict_image(model: nn.Module, meta: dict, img_bgr: np.ndarray) -> dict[str, float]:
    x = bgr_to_tensor(img_bgr, meta["img_size"], meta.get("grayscale", False))
    p = F.softmax(model.eval()(x), 1)[0].numpy()
    return {n: float(v) for n, v in zip(meta["class_names"], p)}


# --------------------------------------------------------- interpretability
@torch.no_grad()
def occlusion_map(model: nn.Module, x: torch.Tensor, target: int, patch: int = 32,
                  stride: int = 16, fill: float = 0.0) -> np.ndarray:
    """Drop in target probability when each patch is grey-boxed (Zeiler & Fergus).

    Returns an (H, W) map in [0, 1]; high = region the prediction depends on.
    """
    model.eval()
    _, _, H, W = x.shape
    base = F.softmax(model(x), 1)[0, target].item()
    heat = np.zeros((H, W), np.float32)
    count = np.zeros((H, W), np.float32)
    batch, boxes = [], []
    ys = list(range(0, max(H - patch, 0) + 1, stride))
    xs = list(range(0, max(W - patch, 0) + 1, stride))
    for y0 in ys:
        for x0 in xs:
            xo = x.clone()
            xo[:, :, y0:y0 + patch, x0:x0 + patch] = fill
            batch.append(xo); boxes.append((y0, x0))
    for i in range(0, len(batch), 32):
        probs = F.softmax(model(torch.cat(batch[i:i + 32])), 1)[:, target].numpy()
        for (y0, x0), p in zip(boxes[i:i + 32], probs):
            heat[y0:y0 + patch, x0:x0 + patch] += max(base - p, 0)
            count[y0:y0 + patch, x0:x0 + patch] += 1
    heat /= count.clip(min=1)
    return heat / heat.max() if heat.max() > 0 else heat


def grad_cam(model: nn.Module, x: torch.Tensor, target: int,
             layer: nn.Module | None = None) -> np.ndarray:
    """Grad-CAM (Selvaraju et al. 2017) on ``layer`` (default: last conv)."""
    layer = layer or last_conv_layer(model)
    acts, grads = {}, {}
    h1 = layer.register_forward_hook(lambda m, i, o: acts.__setitem__("a", o))
    h2 = layer.register_full_backward_hook(lambda m, gi, go: grads.__setitem__("g", go[0]))
    try:
        model.eval()
        x = x.clone().requires_grad_(True)
        out = model(x)
        model.zero_grad()
        out[0, target].backward()
        a, g = acts["a"][0], grads["g"][0]
        cam = F.relu((g.mean((1, 2), keepdim=True) * a).sum(0)).detach().numpy()
    finally:
        h1.remove(); h2.remove()
    cam = cv2.resize(cam, (x.shape[3], x.shape[2]))
    return cam / cam.max() if cam.max() > 0 else cam


def overlay_heatmap(img_bgr: np.ndarray, heat: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    heat = cv2.resize(heat.astype(np.float32), (img_bgr.shape[1], img_bgr.shape[0]))
    colored = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_JET)
    if img_bgr.ndim == 2:
        img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2BGR)
    return cv2.addWeighted(img_bgr, 1 - alpha, colored, alpha, 0)


def save_json(obj, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2))


def subset(ds, n: int, seed: int = 0):
    idx = np.random.default_rng(seed).permutation(len(ds))[:n]
    return Subset(ds, idx.tolist())


# ------------------------------------------------------------ one-call recipe
def run_training(data_dir: str | Path, out_dir: str | Path, arch: str = "resnet18",
                 epochs: int = 10, img_size: int = 224, batch_size: int = 32,
                 pretrained: bool = True, freeze: bool = True, fine_tune_epochs: int = 0,
                 lr: float = 1e-3, balance: str = "none", grayscale: bool = False,
                 val_frac: float = 0.2, seed: int = 0, hflip: bool = True,
                 log: Callable[[str], None] = print) -> dict:
    """Train + evaluate + save everything a report needs.

    ``balance``: "none", "sampler" (weighted sampler) or "loss" (class-weighted
    cross-entropy). Writes model.pt, report.json, confusion_matrix.png and
    history.png into ``out_dir`` and returns the report.
    """
    seed_everything(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tr, va, classes = image_folder_loaders(data_dir, img_size, batch_size, val_frac, grayscale,
                                           balance == "sampler", seed=seed, hflip=hflip)
    log(f"classes: {classes} | train {len(tr.dataset)} | val {len(va.dataset)}")
    model = build_model(arch, len(classes), pretrained, freeze, in_chans=1 if grayscale else 3)
    w = class_weights(tr.dataset.targets, len(classes)) if balance == "loss" else None
    hist = train(model, tr, va, epochs, lr, w, fine_tune_epochs, log=log)
    y, p = predict_proba(model, va)
    rep = classification_report(y, p, classes)
    rep.update({"arch": arch, "pretrained": pretrained, "frozen_backbone": freeze,
                "epochs": epochs, "fine_tune_epochs": fine_tune_epochs, "img_size": img_size,
                "balance": balance})
    save_checkpoint(out / "model.pt", model, arch, classes, img_size, grayscale)
    save_json(rep, out / "report.json")
    plot_confusion(rep["confusion_matrix"], classes, out / "confusion_matrix.png")
    plot_history(hist, out / "history.png")
    log(f"val accuracy {rep['accuracy']:.3f} | balanced {rep['balanced_accuracy']:.3f} | "
        f"macro-F1 {rep['macro_f1']:.3f}")
    return rep


def add_training_args(ap, arch: str = "resnet18", img_size: int = 224, epochs: int = 10) -> None:
    """Common argparse options for the Tier 3 ``train.py`` scripts."""
    ap.add_argument("data", help="ImageFolder root (class sub-folders, or train/ and val/)")
    ap.add_argument("-o", "--out", default="runs/exp")
    ap.add_argument("--arch", default=arch, choices=ARCHS)
    ap.add_argument("--epochs", type=int, default=epochs)
    ap.add_argument("--fine-tune-epochs", type=int, default=0,
                    help="extra epochs with the whole backbone unfrozen (lr 1e-4)")
    ap.add_argument("--img-size", type=int, default=img_size)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--no-pretrained", action="store_true", help="random init (no download)")
    ap.add_argument("--balance", choices=["none", "sampler", "loss"], default="none")
    ap.add_argument("--seed", type=int, default=0)


def training_kwargs(a) -> dict:
    return dict(arch=a.arch, epochs=a.epochs, img_size=a.img_size, batch_size=a.batch_size,
                pretrained=not a.no_pretrained, freeze=not a.no_pretrained,
                fine_tune_epochs=a.fine_tune_epochs, lr=a.lr, balance=a.balance, seed=a.seed)
