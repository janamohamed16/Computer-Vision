"""Word-level benchmark (stretch goal): real handwritten letters -> words ->
segmentation -> CNN -> word accuracy, with and without a lexicon.

    python wordbench.py --model runs/hijja/model.pt --split data/split.csv -o outputs/words

Hijja has no handwritten *word* images, so test words are assembled from
handwritten letters of the held-out TEST split (writers' letters the model
never saw), hand-printed style: one letter after another, right to left, with
random size, baseline and spacing jitter. Each line is then read by the full
pipeline (binarize -> connected components with dot merging -> crop -> CNN).

Two decoders:
  * greedy: the top-1 letter of every glyph;
  * lexicon: among the lexicon words with as many letters as the word has
    glyphs, the one with the highest sum of log-probabilities. This is the
    simplest form of language-model decoding and shows how much word accuracy
    depends on it.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # this folder, for cvcommon/

import cv2
import numpy as np
import torch

from cvcommon import dl
from cvcommon.transfer import read_split
from data import folder_to_letter
from reader import cer
from segment import segment, split_words

# common Modern Standard Arabic / Egyptian words (no hamza seats or teh marbuta,
# which have no class in the letter datasets)
LEXICON = """
مصر القاهرة الجيزة اسكندرية اسوان النيل جامعة طالب طالبة كتاب قلم درس علم عمل بيت باب شمس قمر
نور ماء خبز سوق شارع مدرسة مدينة قرية بلد وطن عربي لغة كلمة حرف رقم صورة عين يد قلب رأس
سلام شكرا مرحبا صباح مساء يوم شهر سنة وقت ليل نهار جديد قديم كبير صغير جميل سريع بطيء طويل قصير
حاسوب برنامج شبكة بحث نظام صوت ضوء لون احمر اخضر ازرق ابيض اسود ذهب فضة حديد خشب ورق
طبيب مريض دواء مستشفى صيدلية حج عمرة مكة حرم زحام امن سلامة طريق سيارة قطار طائرة ميناء
زرع قمح قطن طماطم تمر نخل ورقة مرض فطر حشرة فلاح حقل ارض سماء بحر جبل صحراء رمل ريح مطر
""".split()


# how the reader cuts letters out of a page (see README): column grouping, the
# pen's grey levels, and a wide margin like the Hijja images (ink fills ~40%)
CROP = dict(method="columns", grey_crops=True, pad_frac=0.7)
SETTINGS = {
    "components": dict(method="components"),
    "columns": dict(method="columns"),
    "columns + hijja-like crops": CROP,
}


def ink_crop(img: np.ndarray) -> np.ndarray:
    """Trim a dark-on-white letter image to its ink (with a 1 px margin)."""
    m = img < 128
    if not m.any():
        return img
    ys, xs = np.nonzero(m)
    return img[max(ys.min() - 1, 0):ys.max() + 2, max(xs.min() - 1, 0):xs.max() + 2]


def compose_line(words: list[str], pool: dict[str, list[str]], rng, h: int = 48) -> np.ndarray:
    """White page, dark ink, words right to left, letters right to left."""
    pieces, xs = [], []
    x = 20
    for w in words:   # we lay out left-to-right on a buffer and flip the order at the end
        for ch in w:
            path = pool[ch][rng.integers(len(pool[ch]))]
            g = ink_crop(cv2.imread(path, cv2.IMREAD_GRAYSCALE))
            s = h * rng.uniform(0.75, 1.0) / max(g.shape)
            g = cv2.resize(g, (max(3, int(g.shape[1] * s)), max(3, int(g.shape[0] * s))), interpolation=cv2.INTER_AREA)
            pieces.append(g)
            xs.append(x)
            x += g.shape[1] + int(rng.integers(5, 10))
        x += int(rng.integers(28, 40))
    W = x + 20
    page = np.full((h + 40, W), 255, np.uint8)
    for g, x0 in zip(pieces, xs):
        x1 = W - x0 - g.shape[1]         # mirror the x position: first letter on the right
        y0 = 20 + (h - g.shape[0]) // 2 + int(rng.integers(-3, 4))
        page[y0:y0 + g.shape[0], x1:x1 + g.shape[1]] = np.minimum(page[y0:y0 + g.shape[0], x1:x1 + g.shape[1]], g)
    return page


class GlyphClassifier:
    def __init__(self, model_path):
        self.model, self.meta = dl.load_checkpoint(model_path)
        self.letters = [folder_to_letter(c) for c in self.meta["class_names"]]

    @torch.no_grad()
    def probs(self, crops: list[np.ndarray]) -> np.ndarray:
        # segment() returns white-on-black crops; Hijja/AHCD training images are dark ink on white
        x = torch.cat([dl.bgr_to_tensor(255 - c, self.meta["img_size"], grayscale=True) for c in crops])
        return torch.softmax(self.model(x), 1).numpy()


def lexicon_decode(P: np.ndarray, letters: list[str], lexicon: list[str]) -> str | None:
    cands = [w for w in lexicon if len(w) == len(P) and all(c in letters for c in w)]
    if not cands:
        return None
    logp = np.log(P + 1e-9)
    scores = [sum(logp[i, letters.index(c)] for i, c in enumerate(w)) for w in cands]
    return cands[int(np.argmax(scores))]


def run(model_path: str, split_csv: str, out_dir: str, n_lines: int = 300, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    rows = [r for r in read_split(split_csv) if r["split"] == "test"]
    pool: dict[str, list[str]] = {}
    for r in rows:
        pool.setdefault(folder_to_letter(r["label"]), []).append(r["path"])
    lex = [w for w in LEXICON if all(c in pool for c in w)]
    clf = GlyphClassifier(model_path)
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    lines = []
    for _ in range(n_lines):
        words = [lex[i] for i in rng.choice(len(lex), int(rng.integers(2, 4)), replace=False)]
        lines.append((compose_line(words, pool, rng), words))
    res = {"lines": n_lines, "words": sum(len(w) for _, w in lines), "lexicon_size": len(lex)}
    examples = []
    for method, kw in SETTINGS.items():
        stats = {"greedy": 0, "lexicon": 0}
        cers, seg_ok = [], 0
        for k, (img, words) in enumerate(lines):
            glyph_words = split_words(segment(img, **kw))
            greedy, lexd = [], []
            for gw in glyph_words:
                P = clf.probs([g.crop for g in gw])
                greedy.append("".join(clf.letters[i] for i in P.argmax(1)))
                lexd.append(lexicon_decode(P, clf.letters, lex) or greedy[-1])
            seg_ok += int(len(glyph_words) == len(words) and all(len(g) == len(w) for g, w in zip(glyph_words, words)))
            for name, pred in (("greedy", greedy), ("lexicon", lexd)):
                stats[name] += sum(a == b for a, b in zip(pred, words))
            cers.append(cer("".join(greedy), "".join(words)))
            if kw is CROP and k < 8:
                examples.append((img, words, greedy, lexd))
        res[method] = {"segmentation_correct_lines": seg_ok / n_lines,
                       "char_accuracy_greedy": float(1 - np.mean(cers)),
                       "word_accuracy_greedy": stats["greedy"] / res["words"],
                       "word_accuracy_lexicon": stats["lexicon"] / res["words"]}
    # example sheet
    sheet = []
    for img, words, greedy, lexd in examples:
        im = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        im = cv2.copyMakeBorder(im, 0, 0, 0, max(0, 900 - im.shape[1]), cv2.BORDER_CONSTANT, value=(255, 255, 255))[:, :900]
        sheet.append(im)
        (out / "examples.txt").open("a", encoding="utf-8").write(
            f"truth: {' '.join(words)}\ngreedy: {' '.join(greedy)}\nlexicon: {' '.join(lexd)}\n\n")
    cv2.imwrite(str(out / "example_lines.png"), np.vstack(sheet))
    json.dump(res, open(out / "wordbench.json", "w"), indent=2)
    return res


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--split", default="data/split.csv")
    ap.add_argument("-o", "--out", default="outputs/words")
    ap.add_argument("--lines", type=int, default=300)
    a = ap.parse_args(argv)
    p = Path(a.out) / "examples.txt"
    if p.exists():
        p.unlink()
    print(json.dumps(run(a.model, a.split, a.out, a.lines), indent=2))


if __name__ == "__main__":
    main()
