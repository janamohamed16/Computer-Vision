"""Smoke run: synthetic letters -> train a small CNN -> read synthetic words."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, for cvcommon
import shutil

import cv2

import reader
from cvcommon import dl
from synthetic import make_dataset, render_words

OUT = Path(__file__).parent / "outputs"
WORDS = [["سلام", "عليكم"], ["كتاب", "جديد"], ["مصر", "بلد", "جميل"], ["رسم", "حاسوب"]]


def main() -> None:
    data = OUT / "synthetic_letters"
    if data.exists():
        shutil.rmtree(data)
    make_dataset(data, per_class=40)
    rep = dl.run_training(data, OUT / "run", arch="smallcnn", epochs=15, img_size=32, batch_size=64,
                          pretrained=False, freeze=False, lr=3e-3, grayscale=True, hflip=False)
    r = reader.Reader(OUT / "run" / "model.pt")
    items = []
    for k, ws in enumerate(WORDS):
        img = render_words(ws, seed=k)
        cv2.imwrite(str(OUT / f"line_{k}.png"), img)
        items.append((img, " ".join(ws)))
        print(f"line {k}: truth {' '.join(ws)!r}  read {r.read(img)!r}")
    print(reader.evaluate(r, items))


if __name__ == "__main__":
    main()
