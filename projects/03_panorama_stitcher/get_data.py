"""Download the UDIS-D test set: 1,106 real image pairs to align and stitch.

    python get_data.py          # -> data/udis/testing/<id>/{0,1}.jpg  (about 150 MB)

UDIS-D (Nie et al., "Unsupervised Deep Image Stitching", IEEE TIP 2021) is
the standard benchmark for two-image stitching: pairs of 512x512 frames from
moving-camera videos, with parallax, low texture, low light and changing
exposure. The copy used is inside ``UDIS-D-E.zip`` on Hugging Face
(``dzp62442/SV-UDIS``, 4.8 GB); only the two input frames of each test pair
are read from it, with HTTP range requests.
"""
from __future__ import annotations

import zipfile
from pathlib import Path

OUT = Path(__file__).resolve().parent / "data" / "udis" / "testing"
PREFIX = "UDIS-D-E/UDIS/testing/"


def main():
    from huggingface_hub import HfFileSystem
    z = zipfile.ZipFile(HfFileSystem().open("datasets/dzp62442/SV-UDIS/UDIS-D-E.zip", "rb", block_size=1 << 20))
    names = [n for n in z.namelist() if n.startswith(PREFIX) and n.count("/") == 4 and n[-5:] in ("0.jpg", "1.jpg")]
    for k, n in enumerate(sorted(names)):
        dst = OUT / n[len(PREFIX):]
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(z.read(n))
        if k % 400 == 0:
            print(f"{k}/{len(names)}", flush=True)
    print(f"{len(names) // 2} pairs -> {OUT}")


if __name__ == "__main__":
    main()
