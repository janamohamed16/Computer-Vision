"""Train the CSRNet-style density regressor.

    python train_cnn.py --shanghaitech data/ShanghaiTech --part part_B -o runs/csrnet_B --epochs 60
    python train_cnn.py --points-folder data/my_crowd -o runs/mine --no-pretrained

Random 256x256 crops + flips; loss = pixel MSE on the (x 100 scaled) density
map at stride 8. 10 % of the training images are held out for model selection
(best validation MAE); the chosen model is then scored once on the official
TEST split, which is never used for any decision.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # this folder, for cvcommon/

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

import density as dn
from cvcommon.dl import IMAGENET_MEAN, IMAGENET_STD, device, seed_everything

SCALE = 100.0      # density values are tiny; scaling keeps the MSE well-conditioned
STRIDE = 8


class CrowdDataset(Dataset):
    def __init__(self, samples: list[dn.Sample], crop: int | None = 256, train: bool = True,
                 sigma: float | None = 4.0, max_side: int = 1024):
        self.samples, self.crop, self.train = samples, crop, train
        self.cache = []
        for s in samples:
            img = cv2.imread(str(s.image))
            pts = s.points.copy()
            f = min(1.0, max_side / max(img.shape[:2]))
            if f < 1:
                img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
                pts *= f
            self.cache.append((img, dn.density_map(pts, img.shape[:2], sigma)))

    def __len__(self):
        return len(self.samples) * (4 if self.train else 1)

    def __getitem__(self, i):
        img, D = self.cache[i % len(self.cache)]
        if self.train and self.crop:
            h, w = img.shape[:2]
            c = min(self.crop, h, w) // STRIDE * STRIDE
            y = np.random.randint(0, h - c + 1)
            x = np.random.randint(0, w - c + 1)
            img, D = img[y:y + c, x:x + c], D[y:y + c, x:x + c]
            if np.random.rand() < 0.5:
                img, D = img[:, ::-1], D[:, ::-1]
        h, w = (img.shape[0] // STRIDE) * STRIDE, (img.shape[1] // STRIDE) * STRIDE
        img, D = img[:h, :w], D[:h, :w]
        x = (cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_BGR2RGB).astype(np.float32) / 255 - IMAGENET_MEAN) / IMAGENET_STD
        y = dn.downsample_density(np.ascontiguousarray(D), STRIDE) * SCALE
        return torch.from_numpy(x.transpose(2, 0, 1)).float(), torch.from_numpy(y[None]).float()


def evaluate(model, ds: CrowdDataset) -> dict:
    dev = device()
    model.eval()
    errs = []
    with torch.no_grad():
        for k in range(len(ds)):
            x, y = ds[k]
            pred = model(x[None].to(dev)).sum().item() / SCALE
            errs.append(pred - y.sum().item() / SCALE)
    e = np.array(errs)
    return {"mae": float(np.abs(e).mean()), "rmse": float(np.sqrt((e ** 2).mean())), "n": len(e)}


def train(train_s, val_s, out: Path, epochs: int = 50, lr: float = 1e-4, pretrained: bool = True,
          batch_size: int = 4, sigma: float | None = 4.0, arch: str = "csrnet", max_side: int = 1024,
          log=print) -> dict:
    import time
    seed_everything(0)
    torch.set_num_threads(4)
    out.mkdir(parents=True, exist_ok=True)
    dev = device()
    model = dn.build_model(arch, pretrained).to(dev)
    tr = DataLoader(CrowdDataset(train_s, sigma=sigma, max_side=max_side), batch_size, shuffle=True,
                    num_workers=2, persistent_workers=True)
    va = CrowdDataset(val_s, crop=None, train=False, sigma=sigma, max_side=max_side)
    hist = []
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best = None
    for ep in range(epochs):
        t0 = time.time()
        model.train()
        tot = 0.0
        for x, y in tr:
            x, y = x.to(dev), y.to(dev)
            loss = torch.nn.functional.mse_loss(model(x), y)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item()
        m = evaluate(model, va)
        log(f"epoch {ep + 1:3d}  loss {tot / max(len(tr), 1):.4f}  val MAE {m['mae']:.2f}  RMSE {m['rmse']:.2f}"
            f"  ({time.time() - t0:.0f}s)")
        hist.append({"epoch": ep + 1, "loss": tot / max(len(tr), 1), **m})
        if best is None or m["mae"] < best["mae"]:
            best = {**m, "epoch": ep + 1}
            torch.save({"state_dict": model.state_dict(), "scale": SCALE, "stride": STRIDE, "arch": arch,
                        "max_side": max_side}, out / "model.pt")
    (out / "history.json").write_text(json.dumps(hist, indent=2))
    (out / "report.json").write_text(json.dumps({"best_val": best}, indent=2))
    return best


def load_model(path: str | Path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = dn.build_model(ck.get("arch", "csrnet"), pretrained=False)
    m.load_state_dict(ck["state_dict"])
    return m, ck["scale"]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--shanghaitech")
    g.add_argument("--points-folder", help="folder with images/ and points/ (val = last 20%)")
    ap.add_argument("--part", default="part_B")
    ap.add_argument("--arch", choices=["csrnet", "resnet18"], default="csrnet")
    ap.add_argument("--max-side", type=int, default=1024, help="resize images so the long side is at most this")
    ap.add_argument("-o", "--out", default="runs/csrnet")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--adaptive-sigma", action="store_true", help="geometry-adaptive kernels (dense crowds)")
    a = ap.parse_args(argv)
    if a.shanghaitech:
        s = dn.load_shanghaitech(a.shanghaitech, a.part, "train_data")
    else:
        s = dn.load_points_folder(a.points_folder)
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(s))
    k = max(1, int(round(0.1 * len(s))))
    tr, va = [s[i] for i in idx[k:]], [s[i] for i in idx[:k]]
    best = train(tr, va, Path(a.out), a.epochs, a.lr, not a.no_pretrained,
                 sigma=None if a.adaptive_sigma else 4.0, arch=a.arch, max_side=a.max_side)
    print("best on validation:", best)


if __name__ == "__main__":
    main()
