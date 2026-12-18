"""Download real broadcast tennis frames with labelled court keypoints.

    python get_data.py            # -> data/tennis/{val_400.json, images/, train_120.json, train_images/}

Source: the TennisCourtDetector dataset (Yastrebksv, 2023): 8,841 frames
(1280x720) from TV broadcasts of hard, clay and grass courts, each labelled
with the 14 court keypoints. It is mirrored on Hugging Face as one 7 GB zip
(``Gholamreza/tennis_court_keypoints_dataset``); this script reads only the
frames it needs from inside the zip with HTTP range requests, so it downloads
about 600 MB, not 7 GB.

* ``val_400``: 400 frames drawn at random (seed 0) from the official
  validation split. This is the test set; the method was never tuned on it.
* ``train_120``: 120 frames drawn at random (seed 1) from the official
  training split. These were used to tune the thresholds of ``tennis.py``.

The method has no trained weights, so it needs no more training data.
"""
from __future__ import annotations

import json
import random
import zipfile
from pathlib import Path

REPO = "datasets/Gholamreza/tennis_court_keypoints_dataset/tennis_court_det_dataset.zip"
OUT = Path(__file__).resolve().parent / "data" / "tennis"


def main():
    from huggingface_hub import HfFileSystem
    OUT.mkdir(parents=True, exist_ok=True)
    z = zipfile.ZipFile(HfFileSystem().open(REPO, "rb", block_size=1 << 20))
    for split, name, n, seed, folder in (("val", "val_400", 400, 0, "images"),
                                         ("train", "train_120", 120, 1, "train_images")):
        items = json.loads(z.read(f"data/data_{split}.json"))
        pick = random.Random(seed).sample(items, n)
        (OUT / folder).mkdir(exist_ok=True)
        for k, it in enumerate(pick):
            dst = OUT / folder / f"{it['id']}.png"
            if not dst.exists():
                dst.write_bytes(z.read(f"data/images/{it['id']}.png"))
            if k % 50 == 0:
                print(f"{name}: {k}/{n}", flush=True)
        json.dump(pick, open(OUT / f"{name}.json", "w"))
        print(f"{name}: {n} frames -> {OUT / folder}")


if __name__ == "__main__":
    main()
