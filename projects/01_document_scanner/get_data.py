"""Download real document photos with ground-truth corners.

    python get_data.py     # -> data/midv/... + data/midv/annotations.json

Two public sets of phone photos of identity documents, both with the 4
document corners annotated:
  * MIDV-2020 "DoB mini" (Hugging Face ``zimka/midv-DoB-mini``): 276 photos
    of 31 document types (ID cards, passports, driving licences; mock
    documents with generated faces and data, free for research):
    ``distortion`` = hand-held or on a table at strong angles,
    ``lightning`` = poor or harsh light.
  * MIDV-500 (Arlazarov et al. 2019; Hugging Face ``Noaman/midv500``):
    297 frames of one ID card filmed by two phones (iPhone ``A``, Samsung
    ``S``) in five settings: on a table (T), on a keyboard (K), held in the
    hand (H), on a cluttered desk (C) and partly outside the frame (P).
    Corners come from the annotated document mask; ``P`` frames have their
    true corners outside the image, so they are scored separately.
"""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
SETTINGS = {"T": "table", "K": "keyboard", "H": "in hand", "C": "clutter", "P": "partly outside"}


def mask_quad(mask: np.ndarray) -> list | None:
    m = (mask > 127).astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    peri = cv2.arcLength(c, True)
    for eps in (0.01, 0.02, 0.03, 0.05):
        ap = cv2.approxPolyDP(c, eps * peri, True)
        if len(ap) == 4:
            return ap.reshape(4, 2).astype(float).tolist()
    return cv2.boxPoints(cv2.minAreaRect(c)).tolist()


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(HERE / "data"))
    a = ap.parse_args(argv)
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download
    from PIL import Image
    out = Path(a.out) / "midv"
    items = []
    d = Path(snapshot_download("zimka/midv-DoB-mini", repo_type="dataset", local_dir=Path(a.out) / "download" / "dob"))
    for subset in ("distortion", "lightning"):
        for i, r in enumerate(pq.read_table(d / "data" / f"{subset}-00000-of-00001.parquet").to_pylist()):
            meta = r["markup"]["meta"]
            dst = out / f"midv2020_{subset}" / f"{i:03d}_{meta['template_name']}.jpg"
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB").save(dst, quality=95)
            items.append({"path": str(dst.relative_to(out)), "set": "MIDV-2020", "condition": subset,
                          "doc": meta["template_name"], "quad": meta["card_quad"]})
    d = Path(snapshot_download("Noaman/midv500", repo_type="dataset", local_dir=Path(a.out) / "download" / "midv500"))
    for f in sorted((d / "data").glob("*.parquet")):
        for r in pq.read_table(f).to_pylist():
            name = Path(r["pixel_values"]["path"]).stem          # e.g. CA01_08
            dst = out / "midv500" / f"{name}.jpg"
            mask = np.array(Image.open(io.BytesIO(r["label"]["bytes"])).convert("L"))
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                Image.open(io.BytesIO(r["pixel_values"]["bytes"])).convert("RGB").save(dst, quality=95)
            q = mask_quad(mask)
            if q is None:
                continue
            items.append({"path": str(dst.relative_to(out)), "set": "MIDV-500",
                          "condition": SETTINGS[name[0]], "phone": {"A": "iPhone", "S": "Samsung"}[name[1]],
                          "doc": "alb_id", "quad": q})
    json.dump(items, open(out / "annotations.json", "w"), indent=1)
    from collections import Counter
    print(f"{len(items)} photos:", dict(Counter((i['set'], i['condition']) for i in items)))


if __name__ == "__main__":
    main()
