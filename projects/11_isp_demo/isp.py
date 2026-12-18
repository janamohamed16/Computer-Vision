"""Build-Your-Own-ISP (Project 11): a minimal camera image-signal processor.

Stages (each returns an image you can look at):
    raw (Bayer, 10-14 bit) -> black-level subtraction & normalisation
    -> demosaic (own bilinear implementation, or OpenCV edge-aware / VNG)
    -> white balance (grey-world, white-patch, or the camera's gains)
    -> colour-correction matrix (optional)
    -> sRGB gamma -> 8-bit

Also includes ``simulate_raw`` which turns any photo into a realistic
Bayer RAW (inverse pipeline), so the demo runs without a RAW camera.

    python isp.py sample.npy -o outputs/          # writes every stage
    streamlit run app.py                          # interactive web demo
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np


@dataclass
class RawMeta:
    pattern: str = "RGGB"
    black_level: int = 256
    white_level: int = 4095
    wb_gains: tuple = (2.0, 1.0, 1.6)          # R, G, B multipliers ("as shot")
    ccm: list | None = None                     # 3x3 camera RGB -> sRGB (rows sum to 1)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "RawMeta":
        d = json.loads(Path(path).read_text())
        d["wb_gains"] = tuple(d["wb_gains"])
        return cls(**d)


# ---------------------------------------------------------------- helpers
def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def cfa_masks(shape, pattern: str = "RGGB") -> dict[str, np.ndarray]:
    """Boolean masks for R, G, B sites of a 2x2 Bayer pattern."""
    h, w = shape
    m = {c: np.zeros((h, w), bool) for c in "RGB"}
    for i, c in enumerate(pattern):
        m[c][i // 2::2, i % 2::2] = True
    return m


# ------------------------------------------------------------ inverse ISP
def simulate_raw(rgb8: np.ndarray, meta: RawMeta | None = None, noise: float = 0.004,
                 seed: int = 0) -> tuple[np.ndarray, RawMeta]:
    """Photo (RGB uint8) -> plausible Bayer RAW (uint16) + metadata.

    Undo gamma, undo white balance (cameras see the world greenish), keep
    one colour per pixel, add shot/read noise, scale to the sensor's range.
    """
    meta = meta or RawMeta()
    rng = np.random.default_rng(seed)
    lin = srgb_to_linear(rgb8.astype(np.float32) / 255.0)
    lin = lin / np.array(meta.wb_gains, np.float32)
    m = cfa_masks(lin.shape[:2], meta.pattern)
    mosaic = np.zeros(lin.shape[:2], np.float32)
    for k, c in enumerate("RGB"):
        mosaic[m[c]] = lin[..., k][m[c]]
    mosaic += rng.normal(0, 1, mosaic.shape) * np.sqrt(noise ** 2 + 0.0002 * np.clip(mosaic, 0, None))  # read + shot
    span = meta.white_level - meta.black_level
    raw = np.clip(mosaic * span + meta.black_level, 0, meta.white_level)
    return raw.round().astype(np.uint16), meta


# ------------------------------------------------------------------ stages
def black_level(raw: np.ndarray, meta: RawMeta) -> np.ndarray:
    x = (raw.astype(np.float32) - meta.black_level) / (meta.white_level - meta.black_level)
    return np.clip(x, 0, 1)


def demosaic_bilinear(bayer: np.ndarray, pattern: str = "RGGB") -> np.ndarray:
    """Bilinear demosaicing by normalised convolution (works for any 2x2 CFA)."""
    m = cfa_masks(bayer.shape, pattern)
    k_rb = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], np.float32) / 4
    k_g = np.array([[0, 1, 0], [1, 4, 1], [0, 1, 0]], np.float32) / 4
    out = np.zeros(bayer.shape + (3,), np.float32)
    for k, c in enumerate("RGB"):
        kern = k_g if c == "G" else k_rb
        out[..., k] = cv2.filter2D(bayer * m[c], -1, kern, borderType=cv2.BORDER_REFLECT)
    return out


_CV_CODES = {  # OpenCV names Bayer patterns by the 2nd row's first two pixels
    "RGGB": "BayerBG", "BGGR": "BayerRG", "GRBG": "BayerGB", "GBRG": "BayerGR"}


def demosaic(bayer: np.ndarray, pattern: str = "RGGB", method: str = "bilinear") -> np.ndarray:
    """Returns linear RGB float32 in [0, 1]."""
    if method == "bilinear":
        return np.clip(demosaic_bilinear(bayer, pattern), 0, 1)
    suffix = {"ea": "2RGB_EA", "vng": "2RGB_VNG"}[method]
    code = getattr(cv2, f"COLOR_{_CV_CODES[pattern]}{suffix}")
    b16 = (bayer * 65535).astype(np.uint16) if method == "ea" else (bayer * 255).astype(np.uint8)
    rgb = cv2.demosaicing(b16, code)
    return rgb.astype(np.float32) / (65535.0 if method == "ea" else 255.0)


def white_balance(rgb: np.ndarray, method: str = "camera", gains=None) -> tuple[np.ndarray, np.ndarray]:
    if method == "camera" and gains is not None:
        g = np.array(gains, np.float32)
    elif method == "white_patch":
        ill = np.percentile(rgb.reshape(-1, 3), 99, axis=0)
        g = ill[1] / np.maximum(ill, 1e-6)
    elif method == "none":
        g = np.ones(3, np.float32)
    else:  # grey world
        ill = rgb.reshape(-1, 3).mean(0)
        g = ill[1] / np.maximum(ill, 1e-6)
    return np.clip(rgb * g, 0, 1), g


def color_correct(rgb: np.ndarray, ccm) -> np.ndarray:
    if ccm is None:
        return rgb
    return np.clip(rgb @ np.asarray(ccm, np.float32).T, 0, 1)


def gamma(rgb: np.ndarray, exposure: float = 1.0) -> np.ndarray:
    return (linear_to_srgb(rgb * exposure) * 255 + 0.5).astype(np.uint8)


@dataclass
class ISPConfig:
    demosaic: str = "bilinear"       # bilinear | ea | vng
    wb: str = "camera"               # camera | gray_world | white_patch | none
    use_ccm: bool = True
    exposure: float = 1.0


def run(raw: np.ndarray, meta: RawMeta, cfg: ISPConfig | None = None) -> "OrderedDict[str, np.ndarray]":
    """Full pipeline. Every stage is returned as a displayable uint8 RGB image."""
    cfg = cfg or ISPConfig()
    st: OrderedDict[str, np.ndarray] = OrderedDict()
    x = black_level(raw, meta)
    st["1 raw mosaic (black-level corrected)"] = _show_mosaic(x, meta.pattern)
    rgb = demosaic(x, meta.pattern, cfg.demosaic)
    st["2 demosaiced (linear, camera colour)"] = _show_linear(rgb)
    rgb, _ = white_balance(rgb, cfg.wb, meta.wb_gains)
    st["3 white balanced (linear)"] = _show_linear(rgb)
    if cfg.use_ccm and meta.ccm is not None:
        rgb = color_correct(rgb, meta.ccm)
        st["4 colour corrected (linear)"] = _show_linear(rgb)
    st["5 gamma / sRGB output"] = gamma(rgb, cfg.exposure)
    return st


def _show_linear(rgb: np.ndarray) -> np.ndarray:
    """Linear data shown without gamma: looks dark, which is the point."""
    return (np.clip(rgb, 0, 1) * 255).astype(np.uint8)


def _show_mosaic(x: np.ndarray, pattern: str) -> np.ndarray:
    """Colour-coded Bayer mosaic (each pixel shows only its filter colour)."""
    m = cfa_masks(x.shape, pattern)
    out = np.zeros(x.shape + (3,), np.float32)
    for k, c in enumerate("RGB"):
        out[..., k][m[c]] = x[m[c]]
    return (linear_to_srgb(out * 2) * 255).astype(np.uint8)


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float(10 * np.log10(255 ** 2 / max(mse, 1e-10)))


def load_raw(path: str | Path) -> tuple[np.ndarray, RawMeta]:
    """.npy Bayer (+ sidecar .json) or a real camera RAW via rawpy (optional)."""
    p = Path(path)
    if p.suffix == ".npy":
        meta_p = p.with_suffix(".json")
        return np.load(p), RawMeta.load(meta_p) if meta_p.exists() else RawMeta()
    import rawpy  # pip install rawpy  (DNG, CR2, NEF, ARW ...)
    with rawpy.imread(str(p)) as r:
        pattern = "".join("RGBG"[i] for i in r.raw_pattern.ravel())
        wb = r.camera_whitebalance
        meta = RawMeta(pattern=pattern, black_level=int(np.mean(r.black_level_per_channel)),
                       white_level=int(r.white_level), wb_gains=(wb[0] / wb[1], 1.0, wb[2] / wb[1]),
                       ccm=np.asarray(r.color_matrix)[:3, :3].tolist() if np.any(r.color_matrix) else None)
        return r.raw_image_visible.copy(), meta


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("raw", help=".npy Bayer file (with .json metadata) or a camera RAW (needs rawpy)")
    ap.add_argument("--demosaic", choices=["bilinear", "ea", "vng"], default="bilinear")
    ap.add_argument("--wb", choices=["camera", "gray_world", "white_patch", "none"], default="camera")
    ap.add_argument("--reference", help="the phone's own JPEG of the same shot, for comparison")
    ap.add_argument("-o", "--out", default="outputs")
    a = ap.parse_args(argv)
    raw, meta = load_raw(a.raw)
    stages = run(raw, meta, ISPConfig(a.demosaic, a.wb))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for k, (name, im) in enumerate(stages.items()):
        cv2.imwrite(str(out / f"stage_{k}.png"), cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
        print(f"stage {k}: {name}")
    if a.reference:
        ref = cv2.cvtColor(cv2.imread(a.reference), cv2.COLOR_BGR2RGB)
        final = list(stages.values())[-1]
        if ref.shape == final.shape:
            print(f"PSNR vs reference JPEG: {psnr(final, ref):.2f} dB")
        side = np.hstack([final, cv2.resize(ref, (final.shape[1], final.shape[0]))])
        cv2.imwrite(str(out / "compare_ours_vs_phone.jpg"), cv2.cvtColor(side, cv2.COLOR_RGB2BGR))


if __name__ == "__main__":
    main()
