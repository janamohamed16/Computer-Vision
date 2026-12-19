"""Download Hijja (handwritten Arabic letters) and make a train/val/test split.

    python get_data.py        # -> data/hijja/<NN_name>/*.png + data/split.csv

Source: Hijja (Altwaijry & Al-Turaiki 2021, "Arabic handwriting recognition
system using convolutional neural network", Neural Computing and
Applications), 47,434 letters written by 591 Saudi schoolchildren aged 7-12,
in all positional forms (isolated, initial, medial, final). Copy on Hugging
Face: ``arbml/Hijja2`` (32x32 PNG). Children's handwriting is much harder than
adult datasets such as AHCD, which is why it is used here.

The Hugging Face copy numbers its 29 classes in its own order; ``HIJJA_ORDER``
maps them to letters (checked by looking at samples of every class, see
outputs/hijja_classes.png). Writer ids are not published, so the split is
stratified by class but cannot be grouped by writer (see the README's
limitations).
"""
from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # this folder, for cvcommon/

import numpy as np

from cvcommon.transfer import write_split
from data import FOLDERS, LETTERS

HERE = Path(__file__).resolve().parent
REPO = "arbml/Hijja2"
# Hijja2 label index -> letter
HIJJA_ORDER = "ثتذزفحعطقملظبصشخهءيكرضسغانوجد"
HAMZA_FOLDER = "28_hamza"


def folder_of(letter: str) -> str:
    return HAMZA_FOLDER if letter == "ء" else FOLDERS[LETTERS.index(letter)]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(HERE / "data"))
    a = ap.parse_args(argv)
    import cv2
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download
    from PIL import Image
    out = Path(a.out)
    d = snapshot_download(REPO, repo_type="dataset", local_dir=out / "download")
    rows = []
    samples: dict[int, list] = {}
    for f in sorted(Path(d, "data").glob("*.parquet")):
        for i, r in enumerate(pq.read_table(f).to_pylist()):
            letter = HIJJA_ORDER[int(r["label"])]
            dst = out / "hijja" / folder_of(letter) / f"hijja_{len(rows):05d}.png"
            im = Image.open(io.BytesIO(r["image"]["bytes"])).convert("L")
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                im.save(dst)
            samples.setdefault(int(r["label"]), [])
            if len(samples[int(r["label"])]) < 12:
                samples[int(r["label"])].append(np.array(im))
            rows.append({"path": str(dst), "label": folder_of(letter)})
    rng = np.random.default_rng(0)
    for lab in sorted({r["label"] for r in rows}):
        idx = [k for k, r in enumerate(rows) if r["label"] == lab]
        idx = [idx[k] for k in rng.permutation(len(idx))]
        n_tr, n_va = int(0.7 * len(idx)), int(0.15 * len(idx))
        for j, k in enumerate(idx):
            rows[k]["split"] = "train" if j < n_tr else "val" if j < n_tr + n_va else "test"
    write_split(rows, out / "split.csv", root=out)
    # class sheet: every class with its mapped letter folder, for checking the mapping
    sheet = []
    for lab in range(len(HIJJA_ORDER)):
        row = np.hstack([np.pad(cv2.resize(255 - s, (40, 40)), 2, constant_values=255) for s in samples[lab]])
        tag = np.full((44, 130), 255, np.uint8)
        cv2.putText(tag, folder_of(HIJJA_ORDER[lab]), (2, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 0, 1, cv2.LINE_AA)
        sheet.append(np.hstack([tag, row]))
    (HERE / "outputs").mkdir(exist_ok=True)
    cv2.imwrite(str(HERE / "outputs" / "hijja_classes.png"), np.vstack(sheet))
    from collections import Counter
    c = Counter(r["split"] for r in rows)
    print(f"{len(rows)} letters, {len({r['label'] for r in rows})} classes -> "
          f"train {c['train']} / val {c['val']} / test {c['test']}")


if __name__ == "__main__":
    main()
