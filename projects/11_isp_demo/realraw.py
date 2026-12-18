"""Run the ISP on real phone RAW files (DNG) and measure each stage.

    python get_data.py                       # 33 Pixel-phone DNGs -> data/dng/
    python realraw.py data/dng -o outputs/real

For every DNG (Google Pixel, 12 MP, 14-bit Bayer) this measures:

1. Demosaicing on real sensor data. A real RAW has no full-colour ground
   truth, so we make one: each 2x2 Bayer cell (R, G, G, B) is binned into one
   full-colour pixel (half resolution, no interpolation). That image is
   mosaicked again and demosaiced by each method; PSNR against the binned
   image is the score.
2. White balance. The phone's own auto white balance (stored as the "as shot"
   gains in the DNG) is the reference; grey-world, white-patch and
   shades-of-grey estimates are scored by the angular error of the
   illuminant colour (the standard colour-constancy metric).
3. The whole pipeline against LibRaw (dcraw's successor, via rawpy) with the
   same white balance and colour matrix: PSNR and mean CIELAB colour
   difference (Delta E 1976).
4. The phone's own rendering (the JPEG preview stored inside each DNG),
   compared with ours and LibRaw's, to show how much the phone adds on top
   of a textbook ISP (HDR tone mapping, local contrast, colour styling).
"""
from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # this folder, for cvcommon/

import cv2
import numpy as np

import isp

HERE = Path(__file__).resolve().parent
FLIP = {0: None, 3: cv2.ROTATE_180, 5: cv2.ROTATE_90_COUNTERCLOCKWISE, 6: cv2.ROTATE_90_CLOCKWISE}


def bin2x2(x: np.ndarray, pattern: str) -> np.ndarray:
    """Bayer (H, W) in [0, 1] -> half-res linear RGB with no interpolation."""
    h, w = (x.shape[0] // 2) * 2, (x.shape[1] // 2) * 2
    cells = {}
    for i, c in enumerate(pattern):
        cells.setdefault(c, []).append(x[i // 2:h:2, i % 2:w:2])
    return np.stack([np.mean(cells[c], axis=0) for c in "RGB"], -1).astype(np.float32)


def mosaic(rgb: np.ndarray, pattern: str) -> np.ndarray:
    m = isp.cfa_masks(rgb.shape[:2], pattern)
    out = np.zeros(rgb.shape[:2], np.float32)
    for k, c in enumerate("RGB"):
        out[m[c]] = rgb[..., k][m[c]]
    return out


def psnr_f(a: np.ndarray, b: np.ndarray, border: int = 4) -> float:
    a, b = a[border:-border, border:-border], b[border:-border, border:-border]
    mse = float(np.mean((a - b) ** 2))
    return 10 * np.log10(1.0 / max(mse, 1e-12))


def illuminant(rgb: np.ndarray, method: str) -> np.ndarray:
    px = rgb.reshape(-1, 3)
    px = px[(px.max(1) < 0.98) & (px.min(1) > 0.002)]          # drop clipped / black
    if method == "gray_world":
        e = px.mean(0)
    elif method == "white_patch":
        e = np.percentile(px, 99, axis=0)
    elif method == "shades_of_gray":                               # Minkowski p-norm, p = 6
        e = np.power(np.mean(px ** 6, 0), 1 / 6)
    else:
        raise ValueError(method)
    return e / np.linalg.norm(e)


def angular_error(e1: np.ndarray, e2: np.ndarray) -> float:
    c = float(np.dot(e1, e2) / (np.linalg.norm(e1) * np.linalg.norm(e2)))
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def delta_e(a8: np.ndarray, b8: np.ndarray) -> float:
    la = cv2.cvtColor(a8.astype(np.float32) / 255, cv2.COLOR_RGB2Lab)
    lb = cv2.cvtColor(b8.astype(np.float32) / 255, cv2.COLOR_RGB2Lab)
    return float(np.mean(np.linalg.norm(la - lb, axis=-1)))


def auto_exposure(rgb_lin: np.ndarray, target: float = 0.09) -> float:
    """Exposure gain that puts the median luminance at `target` (0.09 fits the
    phone JPEGs best on the first files; mid-grey 0.18 over-brightens)."""
    y = rgb_lin @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    return float(np.clip(target / max(np.median(y), 1e-4), 0.5, 16))


def tone_curve(rgb_lin: np.ndarray, ev: float, contrast: float = 0.5) -> np.ndarray:
    """Exposure + sRGB gamma + a global S-curve (smoothstep blend), uint8."""
    x = isp.linear_to_srgb(rgb_lin * ev)
    x = (1 - contrast) * x + contrast * (x * x * (3 - 2 * x))
    return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)


def to_display(lin: np.ndarray, gains, ccm, ev: float) -> np.ndarray:
    """Camera-RGB linear -> sRGB in [0, 1] (for PSNR in a perceptual space)."""
    return isp.linear_to_srgb(isp.color_correct(np.clip(lin * np.array(gains, np.float32), 0, 1), ccm) * ev)


def process(path: Path, out: Path, save_visuals: bool) -> dict:
    import rawpy
    raw, meta = isp.load_raw(path)
    with rawpy.imread(str(path)) as r:
        flip = r.sizes.flip
        black = np.array(r.black_level_per_channel, np.float32)
        libraw = r.postprocess(use_camera_wb=True, no_auto_bright=True, output_bps=8, gamma=(2.4, 12.92),
                               output_color=rawpy.ColorSpace.sRGB, half_size=True)
        try:
            th = r.extract_thumb()
            phone = cv2.cvtColor(cv2.imdecode(np.frombuffer(th.data, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB) \
                if th.format == rawpy.ThumbFormat.JPEG else None
        except Exception:
            phone = None
    rot = FLIP.get(flip)
    x = isp.black_level(raw, meta)
    res = {"file": path.name, "size": list(raw.shape), "pattern": meta.pattern,
           "as_shot_gains": [round(g, 3) for g in meta.wb_gains]}

    # 1. demosaicing against the binned half-res image (centre crop for speed)
    gt = bin2x2(x, meta.pattern)
    h, w = gt.shape[:2]
    cy, cx = h // 2, w // 2
    s = min(512, cy, cx)
    gt_c = np.ascontiguousarray(gt[cy - s:cy + s, cx - s:cx + s])
    mos = mosaic(gt_c, meta.pattern)
    # scored after white balance, colour matrix, exposure and gamma, i.e. on
    # the image as displayed (linear PSNR would be inflated by dark pixels)
    ev_c = auto_exposure(isp.color_correct(np.clip(gt_c * np.array(meta.wb_gains, np.float32), 0, 1), meta.ccm))
    gt_d = to_display(gt_c, meta.wb_gains, meta.ccm, ev_c)
    res["demosaic_psnr_db"] = {}
    for m in ("bilinear", "ea", "vng"):
        dm = to_display(isp.demosaic(mos, meta.pattern, m), meta.wb_gains, meta.ccm, ev_c)
        res["demosaic_psnr_db"][m] = round(float(psnr_f(dm, gt_d)), 2)

    # 2. white balance: illuminant estimates vs the phone's as-shot gains
    ref_ill = 1 / np.array(meta.wb_gains, np.float32)
    ref_ill /= np.linalg.norm(ref_ill)
    res["wb_angular_error_deg"] = {m: round(angular_error(illuminant(gt, m), ref_ill), 2)
                                   for m in ("gray_world", "white_patch", "shades_of_gray")}

    # 3. full pipeline vs LibRaw (same WB + colour matrix), at LibRaw's half size
    stages = isp.run(raw, meta, isp.ISPConfig(demosaic="ea", wb="camera"))
    ours = list(stages.values())[-1]
    ours_half = cv2.resize(ours, (libraw.shape[1], libraw.shape[0]) if rot is None or rot == cv2.ROTATE_180
                           else (libraw.shape[0], libraw.shape[1]), interpolation=cv2.INTER_AREA)
    if rot is not None:
        ours_half = cv2.rotate(ours_half, rot)
    if ours_half.shape != libraw.shape:
        ours_half = cv2.resize(ours_half, (libraw.shape[1], libraw.shape[0]), interpolation=cv2.INTER_AREA)
    res["vs_libraw"] = {"psnr_db": round(isp.psnr(ours_half, libraw), 2), "delta_e": round(delta_e(ours_half, libraw), 2)}

    # 4. the phone's own rendering (embedded preview JPEG)
    lin = isp.color_correct(isp.white_balance(isp.demosaic(x, meta.pattern, "ea"), "camera", meta.wb_gains)[0], meta.ccm)
    ev = auto_exposure(lin)
    ours_ae = tone_curve(lin, ev)
    if rot is not None:
        ours_ae = cv2.rotate(ours_ae, rot)
    if phone is not None:
        size = (phone.shape[1], phone.shape[0])
        a = cv2.resize(ours_half, size, interpolation=cv2.INTER_AREA)
        b = cv2.resize(ours_ae, size, interpolation=cv2.INTER_AREA)
        c = cv2.resize(libraw, size, interpolation=cv2.INTER_AREA)
        res["vs_phone_jpeg"] = {"ours_delta_e": round(delta_e(a, phone), 2),
                                "ours_auto_exposure_delta_e": round(delta_e(b, phone), 2),
                                "libraw_delta_e": round(delta_e(c, phone), 2), "exposure_gain": round(ev, 2)}
        if save_visuals:
            tiles = [("ours (textbook ISP)", a), ("ours + auto exposure + S-curve", b), ("LibRaw", c), ("phone's own JPEG", phone)]
            row = []
            for name, im in tiles:
                im = im.copy()
                cv2.putText(im, name, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 3, cv2.LINE_AA)
                cv2.putText(im, name, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 1, cv2.LINE_AA)
                row.append(im)
            cv2.imwrite(str(out / f"{path.stem}_compare.jpg"), cv2.cvtColor(np.hstack(row), cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, 88])
    if save_visuals:
        strip = []
        for k, im in enumerate(stages.values()):
            im = cv2.resize(im, (im.shape[1] // 8, im.shape[0] // 8), interpolation=cv2.INTER_AREA)
            strip.append(cv2.rotate(im, rot) if rot is not None else im)
        cv2.imwrite(str(out / f"{path.stem}_stages.jpg"), cv2.cvtColor(np.hstack(strip), cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 88])
        # demosaic close-up: 128 px of the binned crop, upscaled
        z = slice(s - 64, s + 64)
        tiles = [gt_c[z, z]] + [isp.demosaic(mos, meta.pattern, m)[z, z] for m in ("bilinear", "ea", "vng")]
        tiles = [cv2.resize((to_display(t, meta.wb_gains, meta.ccm, ev_c) * 255).astype(np.uint8),
                            (384, 384), interpolation=cv2.INTER_NEAREST) for t in tiles]
        cv2.imwrite(str(out / f"{path.stem}_demosaic_zoom.png"), cv2.cvtColor(np.hstack(tiles), cv2.COLOR_RGB2BGR))
    return res


def summarize(rows: list[dict]) -> dict:
    def stat(vals):
        v = np.array(vals, np.float64)
        return {"mean": round(float(v.mean()), 2), "median": round(float(np.median(v)), 2)}
    s = {"n": len(rows),
         "demosaic_psnr_db": {m: stat([r["demosaic_psnr_db"][m] for r in rows]) for m in ("bilinear", "ea", "vng")},
         "wb_angular_error_deg": {m: stat([r["wb_angular_error_deg"][m] for r in rows])
                                  for m in ("gray_world", "white_patch", "shades_of_gray")},
         "vs_libraw": {k: stat([r["vs_libraw"][k] for r in rows]) for k in ("psnr_db", "delta_e")}}
    ph = [r["vs_phone_jpeg"] for r in rows if "vs_phone_jpeg" in r]
    if ph:
        s["vs_phone_jpeg"] = {k: stat([p[k] for p in ph]) for k in ph[0]}
    return s


def to_markdown(s: dict) -> str:
    d, wb, lr = s["demosaic_psnr_db"], s["wb_angular_error_deg"], s["vs_libraw"]
    md = [f"Results on {s['n']} real DNG photos (mean / median).", "",
          "| demosaicing (PSNR vs binned ground truth) | mean | median |", "|---|---|---|"]
    md += [f"| {m} | {d[m]['mean']:.2f} dB | {d[m]['median']:.2f} dB |" for m in d]
    md += ["", "| white balance (angular error vs phone AWB) | mean | median |", "|---|---|---|"]
    md += [f"| {m.replace('_', ' ')} | {wb[m]['mean']:.2f}° | {wb[m]['median']:.2f}° |" for m in wb]
    md += ["", "| whole pipeline vs LibRaw | mean | median |", "|---|---|---|",
           f"| PSNR | {lr['psnr_db']['mean']:.2f} dB | {lr['psnr_db']['median']:.2f} dB |",
           f"| colour difference (Delta E 76) | {lr['delta_e']['mean']:.2f} | {lr['delta_e']['median']:.2f} |"]
    if "vs_phone_jpeg" in s:
        p = s["vs_phone_jpeg"]
        md += ["", "| colour difference vs the phone's own JPEG (Delta E 76) | mean | median |", "|---|---|---|",
               f"| ours (fixed exposure) | {p['ours_delta_e']['mean']:.2f} | {p['ours_delta_e']['median']:.2f} |",
               f"| ours + auto exposure + S-curve | {p['ours_auto_exposure_delta_e']['mean']:.2f} | {p['ours_auto_exposure_delta_e']['median']:.2f} |",
               f"| LibRaw | {p['libraw_delta_e']['mean']:.2f} | {p['libraw_delta_e']['median']:.2f} |"]
    return "\n".join(md) + "\n"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", nargs="?", default=str(HERE / "data" / "dng"))
    ap.add_argument("-o", "--out", default=str(HERE / "outputs" / "real"))
    ap.add_argument("--visuals", type=int, default=4, help="save comparison images for the first N files")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(a.folder).glob("*.dng"))
    rows = []
    for k, f in enumerate(files):
        rows.append(process(f, out, k < a.visuals))
        print(f"{k + 1}/{len(files)} {f.name}: {rows[-1]['demosaic_psnr_db']} WB {rows[-1]['wb_angular_error_deg']} "
              f"libraw {rows[-1]['vs_libraw']}", flush=True)
    s = summarize(rows)
    json.dump({"summary": s, "per_file": rows}, open(out / "results.json", "w"), indent=1)
    md = to_markdown(s)
    (out / "results.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
