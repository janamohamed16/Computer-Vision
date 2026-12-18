"""Merge a synthetic 5-exposure desert bracket, with and without ghost removal."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, for cvcommon

import cv2
import numpy as np

import hdr
from synthetic import bracket

OUT = Path(__file__).parent / "outputs"


def log_error(E: np.ndarray, truth: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Mean |log2| error after normalising the unknown global scale."""
    a, b = hdr.luminance(E), hdr.luminance(truth)
    m = np.ones(a.shape, bool) if mask is None else mask
    d = np.log2(a[m] + 1e-6) - np.log2(b[m] + 1e-6)
    return float(np.mean(np.abs(d - np.median(d))))


def main() -> None:
    OUT.mkdir(exist_ok=True)
    imgs, times, E_true = bracket()
    for k, (im, t) in enumerate(zip(imgs, times)):
        cv2.imwrite(str(OUT / f"bracket_{k}_t{t:.4f}.jpg"), im)
    E = hdr.merge_radiance(imgs, times)
    E_dg = hdr.merge_radiance(imgs, times, deghost=True)
    cv2.imwrite(str(OUT / "radiance.hdr"), E_dg)
    cv2.imwrite(str(OUT / "hdr_reinhard.jpg"), hdr.reinhard(E))
    cv2.imwrite(str(OUT / "hdr_reinhard_deghosted.jpg"), hdr.reinhard(E_dg))
    cv2.imwrite(str(OUT / "hdr_durand_deghosted.jpg"), hdr.durand(E_dg))
    cv2.imwrite(str(OUT / "exposure_fusion_mertens.jpg"), hdr.mertens(imgs))
    ghost_region = np.zeros(E.shape[:2], bool)
    ghost_region[int(0.45 * E.shape[0]):int(0.9 * E.shape[0]), 470:495] = True
    print(f"radiance error (log2 stops): whole image {log_error(E, E_true):.3f}, "
          f"ghost region {log_error(E, E_true, ghost_region):.3f} -> deghosted {log_error(E_dg, E_true, ghost_region):.3f}")
    for name, im in (("middle exposure", imgs[2]), ("HDR + Reinhard", hdr.reinhard(E_dg)),
                     ("HDR + Durand", hdr.durand(E_dg))):
        hi, lo = hdr.clipped_fraction(im)
        print(f"{name:16s}: {100 * hi:5.1f}% blown out, {100 * lo:5.1f}% crushed")


if __name__ == "__main__":
    main()
