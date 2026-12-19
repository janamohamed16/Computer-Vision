"""Crowd density building blocks: density maps, data loading, three counters.

    1. Classical baseline: per-cell edge/texture features -> ridge regression
    2. Blob counting: Laplacian-of-Gaussian head blobs at the expected scale
    3. CNN density regression: a light CSRNet-style network (VGG front end,
       dilated back end) trained to predict a density map whose sum = count
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


# ---------------------------------------------------------------- targets
def density_map(points: np.ndarray, shape: tuple[int, int], sigma: float | None = 4.0,
                adaptive_k: int = 3) -> np.ndarray:
    """Sum-preserving Gaussian density map from head points (x, y).

    ``sigma=None`` uses geometry-adaptive kernels (sigma = 0.3 x mean
    distance to the k nearest heads), as in MCNN / CSRNet for dense crowds.
    """
    h, w = shape
    D = np.zeros((h, w), np.float32)
    pts = np.asarray(points, np.float32).reshape(-1, 2)
    if len(pts) == 0:
        return D
    if sigma is None and len(pts) > adaptive_k:
        from scipy.spatial import cKDTree
        d, _ = cKDTree(pts).query(pts, k=adaptive_k + 1)
        sigmas = np.clip(0.3 * d[:, 1:].mean(1), 1.5, 20)
    else:
        sigmas = np.full(len(pts), sigma or 4.0)
    for (x, y), s in zip(pts, sigmas):
        xi, yi = int(round(x)), int(round(y))
        if not (0 <= xi < w and 0 <= yi < h):
            continue
        r = int(3 * s)
        x0, x1, y0, y1 = max(0, xi - r), min(w, xi + r + 1), max(0, yi - r), min(h, yi + r + 1)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        g = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * s * s))
        D[y0:y1, x0:x1] += g / g.sum()        # each head integrates to 1 (border-cropped too)
    return D


def downsample_density(D: np.ndarray, factor: int) -> np.ndarray:
    """Sum-pool so the count is preserved at the network's output resolution."""
    h, w = D.shape
    H, W = h // factor, w // factor
    return D[:H * factor, :W * factor].reshape(H, factor, W, factor).sum((1, 3))


# ------------------------------------------------------------------ data
@dataclass
class Sample:
    image: Path
    points: np.ndarray


def load_shanghaitech(root: str | Path, part: str = "part_B", split: str = "train_data") -> list[Sample]:
    """ShanghaiTech layout: <root>/<part>/<split>/images/IMG_1.jpg + ground-truth/GT_IMG_1.mat."""
    from scipy.io import loadmat
    d = Path(root) / part / split
    out = []
    for img in sorted((d / "images").glob("*.jpg"), key=lambda p: int(p.stem.split("_")[-1])):
        mat = loadmat(d / "ground-truth" / f"GT_{img.stem}.mat")
        pts = mat["image_info"][0, 0][0, 0][0].astype(np.float32)
        out.append(Sample(img, pts))
    return out


def load_points_folder(root: str | Path) -> list[Sample]:
    """Generic layout: images/*.jpg + points/<stem>.txt (one 'x y' per line, or .npy)."""
    root = Path(root)
    out = []
    for img in sorted((root / "images").glob("*")):
        txt, npy = root / "points" / f"{img.stem}.txt", root / "points" / f"{img.stem}.npy"
        pts = np.load(npy) if npy.exists() else np.loadtxt(txt, ndmin=2) if txt.exists() else np.empty((0, 2))
        out.append(Sample(img, np.asarray(pts, np.float32).reshape(-1, 2)))
    return out


# ------------------------------------------------- 1. classical baseline
def cell_features(gray: np.ndarray, cell: int = 32) -> np.ndarray:
    """Per-cell [edge density, mean gradient, intensity std, blob response]."""
    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 50, 150) > 0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    mag = cv2.magnitude(gx, gy)
    log = np.abs(cv2.Laplacian(cv2.GaussianBlur(gray, (0, 0), 3).astype(np.float32), cv2.CV_32F))
    H, W = gray.shape[0] // cell, gray.shape[1] // cell
    feats = []
    for arr in (edges.astype(np.float32), mag, gray.astype(np.float32), log):
        a = arr[:H * cell, :W * cell].reshape(H, cell, W, cell)
        feats.append(a.std((1, 3)) if arr is gray else a.mean((1, 3)))
    return np.stack(feats, -1)                                   # (H, W, 4)


class TextureRegressor:
    """Count per cell = ridge regression on texture features (Week 4/14)."""

    def __init__(self, cell: int = 32):
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import PolynomialFeatures, StandardScaler
        self.cell = cell
        self.model = make_pipeline(StandardScaler(), PolynomialFeatures(2), Ridge(alpha=1.0))

    def fit(self, samples: list[Sample]) -> "TextureRegressor":
        X, y = [], []
        for s in samples:
            gray = cv2.imread(str(s.image), cv2.IMREAD_GRAYSCALE)
            F = cell_features(gray, self.cell)
            D = downsample_density(density_map(s.points, gray.shape), self.cell)[:F.shape[0], :F.shape[1]]
            X.append(F.reshape(-1, F.shape[-1])); y.append(D.ravel())
        self.model.fit(np.concatenate(X), np.concatenate(y))
        return self

    def predict_map(self, gray: np.ndarray) -> np.ndarray:
        F = cell_features(gray, self.cell)
        return np.clip(self.model.predict(F.reshape(-1, F.shape[-1])).reshape(F.shape[:2]), 0, None)


# ------------------------------------------------------- 2. blob counting
def count_blobs(gray: np.ndarray, head_px: float = 10.0, thresh: float = 0.4,
                dark: bool = True) -> np.ndarray:
    """Head candidates as scale-normalised LoG maxima at the expected head size.

    ``dark=True`` looks for heads darker than their surroundings (hair seen
    from above against clothing / floor). ``thresh`` is in scale-normalised
    LoG units (about 1.0-1.5 for a high-contrast head); lower it for
    low-contrast footage. Works for sparse/medium crowds; dense crowds merge
    heads, which is why the CNN density approach exists.
    """
    g = gray.astype(np.float32) / 255.0
    s = head_px / 2.8                       # sigma = r / sqrt(2) for a blob of radius r
    resp = s * s * cv2.Laplacian(cv2.GaussianBlur(g, (0, 0), s), cv2.CV_32F, ksize=3)
    resp = resp if dark else -resp
    k = max(3, int(head_px * 0.8) | 1)
    peaks = (resp == cv2.dilate(resp, np.ones((k, k), np.uint8))) & (resp > thresh)
    ys, xs = np.nonzero(peaks)
    return np.stack([xs, ys], 1).astype(np.float32)


# ---------------------------------------------- 3. CNN density regression
def build_csrnet(pretrained: bool = True, light: bool = True):
    """CSRNet (Li et al. 2018): VGG-16 conv1-conv4 front end + dilated back end.

    ``light`` halves the back-end width for CPU training. Output stride 8.
    """
    import torch.nn as nn
    import torchvision.models as tvm
    vgg = tvm.vgg16(weights="DEFAULT" if pretrained else None)
    front = nn.Sequential(*list(vgg.features.children())[:23])   # up to conv4_3 + ReLU
    c = [512, 512, 512, 256, 128, 64]
    if light:
        c = [v // 2 for v in c]
    layers, cin = [], 512
    for co in c:
        layers += [nn.Conv2d(cin, co, 3, padding=2, dilation=2), nn.ReLU(inplace=True)]
        cin = co
    back = nn.Sequential(*layers, nn.Conv2d(cin, 1, 1))
    return nn.Sequential(front, back)


class ResNetDensity:
    """Lighter alternative for CPU: ImageNet ResNet-18 up to layer3 (stride 16),
    2x upsampling and a small conv decoder -> density at stride 8."""

    @staticmethod
    def build(pretrained: bool = True):
        import torch.nn as nn
        import torchvision.models as tvm
        r = tvm.resnet18(weights="DEFAULT" if pretrained else None)
        front = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2, r.layer3)
        back = nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                             nn.Conv2d(256, 128, 3, padding=2, dilation=2), nn.ReLU(inplace=True),
                             nn.Conv2d(128, 64, 3, padding=2, dilation=2), nn.ReLU(inplace=True),
                             nn.Conv2d(64, 1, 1))
        return nn.Sequential(front, back)


def build_model(arch: str = "csrnet", pretrained: bool = True):
    return ResNetDensity.build(pretrained) if arch == "resnet18" else build_csrnet(pretrained)


def predict_density(model, img_bgr: np.ndarray) -> np.ndarray:
    import torch
    from cvcommon.dl import IMAGENET_MEAN, IMAGENET_STD
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    x = (rgb - IMAGENET_MEAN) / IMAGENET_STD
    x = torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0).float()
    model.eval()
    with torch.no_grad():
        return model(x)[0, 0].clamp(min=0).numpy()
