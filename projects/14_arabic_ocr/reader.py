"""Full-word reader (stretch goal): segment -> classify each glyph -> join.

    python reader.py page.png --model runs/ahcd/model.pt
    python reader.py words/ --model runs/ahcd/model.pt --truth truth.tsv   # word accuracy

truth.tsv: ``filename<TAB>arabic text`` per line.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch

from cvcommon import dl
from cvcommon.io import imread, list_images
from data import folder_to_letter
from segment import segment, split_words


class Reader:
    def __init__(self, model_path: str | Path):
        self.model, self.meta = dl.load_checkpoint(model_path)
        self.letters = [folder_to_letter(c) for c in self.meta["class_names"]]

    @torch.no_grad()
    def classify(self, crops: list[np.ndarray]) -> list[tuple[str, float]]:
        if not crops:
            return []
        x = torch.cat([dl.bgr_to_tensor(c, self.meta["img_size"], grayscale=True) for c in crops])
        p = torch.softmax(self.model(x), 1)
        conf, idx = p.max(1)
        return [(self.letters[i], float(c)) for i, c in zip(idx.tolist(), conf.tolist())]

    def read(self, img: np.ndarray) -> str:
        glyphs = segment(img)
        words = split_words(glyphs)
        out = []
        for w in words:
            out.append("".join(ch for ch, _ in self.classify([g.crop for g in w])))
        return " ".join(out)       # logical (reading) order: first word = rightmost


def cer(pred: str, truth: str) -> float:
    prev = list(range(len(truth) + 1))
    for i, a in enumerate(pred, 1):
        cur = [i]
        for j, b in enumerate(truth, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a != b)))
        prev = cur
    return prev[-1] / max(len(truth), 1)


def evaluate(reader: Reader, items: list[tuple[np.ndarray, str]]) -> dict:
    preds = [reader.read(img) for img, _ in items]
    truths = [t for _, t in items]
    pw = [w for p in preds for w in p.split()]
    tw = [w for t in truths for w in t.split()]
    word_hits = sum(p.split() == t.split() for p, t in zip(preds, truths))
    word_level = sum(a == b for p, t in zip(preds, truths) for a, b in zip(p.split(), t.split()))
    return {"samples": len(items),
            "char_accuracy": float(1 - np.mean([cer(p.replace(" ", ""), t.replace(" ", ""))
                                                for p, t in zip(preds, truths)])),
            "word_accuracy": word_level / max(len(tw), 1),
            "line_exact_match": word_hits / max(len(items), 1),
            "predicted_words": len(pw), "true_words": len(tw)}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("--model", required=True)
    ap.add_argument("--truth", help="TSV of filename<TAB>text for word-level accuracy")
    a = ap.parse_args(argv)
    r = Reader(a.model)
    paths = list_images(a.input)
    if a.truth:
        gt = dict(line.split("\t", 1) for line in Path(a.truth).read_text(encoding="utf-8").splitlines() if "\t" in line)
        items = [(imread(p), gt[p.name].strip()) for p in paths if p.name in gt]
        print(evaluate(r, items))
    else:
        for p in paths:
            print(f"{p.name}: {r.read(imread(p))}")


if __name__ == "__main__":
    main()
