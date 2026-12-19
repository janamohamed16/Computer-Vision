# 14 · Arabic OCR Character / Word Classifier

Classical segmentation of Arabic letters followed by a CNN classifier, then a
full-word reader, trained and tested on **real children's handwriting (Hijja)**.

## Results on Hijja

**Data.** Hijja (Altwaijry & Al-Turaiki 2021): **47,434 handwritten Arabic
letters** by 591 Saudi schoolchildren aged 7 to 12, 29 classes (28 letters
plus hamza), in all positional forms, 32x32 grey images (`get_data.py`, the
`arbml/Hijja2` copy on Hugging Face). Children's writing is much harder than
adult sets such as AHCD, where CNNs pass 97%. The split is stratified by
class: **33,190 train / 7,103 val / 7,141 test**. The public copy has no
writer ids, so the split cannot keep a child's letters on one side; scores
can be a little optimistic for writers never seen.

### 1. Letter classifier

| model | test accuracy | macro-F1 | CPU training |
|---|---|---|---|
| ResNet-18 (ImageNet), 1-channel, 64 px, head + fine-tune (`train.py`) | 72.4% | 0.720 | 41 min |
| **small CNN from scratch, 32 px** (`hijja_cnn.py`, 20 epochs) | **89.4%** | **0.889** | 77 min |

The Hijja paper reports 88% with its own CNN, so the from-scratch model is at
the published level. The ImageNet backbone is the wrong tool here: a 32x32
grey letter upscaled to 64 px looks nothing like a photo, and on a CPU it
cannot be trained long enough. A small VGG-style network with augmentation
suited to handwriting (rotation, scale, shear, shift, random erasing, and no
flips, because a mirrored letter is another letter) learns the strokes
directly. The hardest classes are dal, thal, feh and noon (F1 0.76 to 0.81).
The most frequent confusions are letters that differ only by their dots
(feh and qaf, theh and teh, jeem and hah, ghain and feh in their initial
forms) or by a small stroke that children often skip or blur (dal and lam,
seen and sad).

<img src="outputs/hijja_cnn/confusion_matrix.png" width="560">

### 2. Word reader (stretch goal, `wordbench.py`)

Hijja has no word images, so test lines are built from **test-split letters**
(children's letters the model never trained on). The letters are hand-printed
one after another, right to left, with random size, baseline and spacing, as
on a form with letter boxes. Each line holds 2 or 3 words from an 89-word
lexicon. The full reader then runs on the page image: binarise, segment,
crop, classify, split into words. The benchmark has 300 lines and 749 words.

| reader setting | lines segmented correctly | letter accuracy | word accuracy | word accuracy with lexicon |
|---|---|---|---|---|
| first version: components + dot merging, tight crops, 89% CNN | 16% | 28% | 3% | 30% |
| column grouping | 66% | 43% | 5% | 64% |
| column grouping + Hijja-like crops | 66% | 75% | 40% | 80% |
| **the same + CNN fine-tuned on reader crops** (`reader_finetune.py`) | **66%** | **82%** | **53%** | **82%** |

The first three rows use the 89.4% CNN. The last row uses the fine-tuned model
([`outputs/hijja_reader/model.pt`](outputs/hijja_reader/model.pt)). The
greedy reader takes the top letter for each glyph. The lexicon reader picks
the lexicon word of the right length with the highest total log-probability.

**What we fixed, and what each fix shows.**

* **Segmentation.** Children often lift the pen in the middle of a letter, so
  one letter becomes several components. The size rule that attaches dots
  then turns the larger pieces into extra "letters". For hand-printed text,
  each letter owns its own columns, so grouping components that overlap in x
  (`segment(method="columns")`) keeps broken strokes and dots together. It
  raises the share of correctly segmented lines from 16% to 66%. Word
  splitting now uses 2.5 times the median gap between letters instead of the
  letter width, because word gaps and wide letters had similar sizes.
* **Crop normalisation matters as much as the classifier.** The same CNN
  scores 90% on Hijja images but only 51% on the reader's crops of the same
  letters. A Hijja letter fills only about 40% of its image, while the
  reader's crops were tight (80%) and binary. Cutting the pen's grey levels
  with a matching margin (`grey_crops=True, pad_frac=0.7`) brings it to 79%.
  Fine-tuning the CNN for 5 epochs on letters cut out by the reader itself
  raises it to **84%** (test letters, reader view).
* **The lexicon is worth a lot.** Greedy word accuracy is limited because a
  word is right only if every letter is right (0.84^4 is about 0.5). Choosing
  among 89 known words with the letter probabilities reaches 82%. A real
  form reader would use the field's dictionary (names, cities), or a
  character language model for open text.
* **What is left.** One line in three is still mis-segmented, mostly letters
  that touch their neighbour after the random spacing, or a stroke far from
  its letter body. Lines in [`outputs/words/example_lines.png`](outputs/words/example_lines.png),
  reads in [`outputs/words/examples.txt`](outputs/words/examples.txt).
  Cursive Arabic (connected letters) needs a segmentation-free model such as
  CRNN + CTC trained on KHATT or IFN/ENIT. This classical reader covers
  boxed or hand-printed forms.

Example (truth / greedy / lexicon):

```text
truth:   قصير يد ابيض        ضوء كتاب جديد       اسوان نخل جبل
greedy:  قصير يد ابءيض       ضاعء كتاد بديط       اسواء نخل جبل
lexicon: قصير يد النيل       سماء كتاب جديد       اسوان نخل جبل
```

```bash
pip install -r requirements.txt
python get_data.py                                   # Hijja -> data/hijja + data/split.csv
python hijja_cnn.py data/split.csv -o runs/hijja_cnn --epochs 20
python reader_finetune.py --model runs/hijja_cnn/model.pt -o runs/hijja_reader
python wordbench.py --model runs/hijja_reader/model.pt -o outputs/words
python train.py data/split.csv -o runs/hijja --arch resnet18 --img-size 64 --fine-tune-epochs 3   # transfer baseline
```

## Synthetic letters (pipeline check)

### Pipeline
* `segment.py` (Week 14): Otsu binarisation (any polarity) → connected
  components → **dots / hamza merged** with the letter body they overlap →
  right-to-left ordering → square 32x32 crops (AHCD format) → word splitting
  at wide gaps.
* `data.py`: converts **AHCD** (and Hijja-style) CSVs into an ImageFolder tree
  (handles AHCD's column-major storage; classes `00_alef` ... `27_yeh`).
* `train.py`: transfer-learned **ResNet-18 adapted to 1 channel** (or a small
  CNN from scratch); horizontal flips disabled (a mirrored letter is a
  different letter).
* Stretch goal: `reader.py` chains segmentation and classification into a
  **word reader** and reports character accuracy, **word accuracy** and
  exact-line matches.

### Run
```bash
python data.py ahcd ~/Downloads/ahcd -o data/ahcd
python train.py data/ahcd -o runs/ahcd --arch resnet18 --img-size 64 --epochs 10
python reader.py lines/ --model runs/ahcd/model.pt --truth truth.tsv
python demo.py      # font-rendered letters, ~30 s on CPU
```

### Results (synthetic data: a pipeline check, not a benchmark)

Small CNN on font-rendered letters (40 per class): 80 % letter accuracy;
4 test lines read with 88 % character accuracy and 67 % word accuracy.
Most word errors come from a single wrong letter, and kaf (ك) is sometimes
split in two by segmentation: both show why word accuracy is much lower than
character accuracy (the point the stretch goal makes).

| Test line 0 | Test line 2 |
|---|---|
| <img src="outputs/line_0.png" width="420"> | <img src="outputs/line_2.png" width="420"> |

| Letter confusion matrix | Training curves |
|---|---|
| <img src="outputs/run/confusion_matrix.png" width="420"> | <img src="outputs/run/history.png" width="420"> |

Console output of `python demo.py`:

```text
classes: ['00_alef', '01_beh', '02_teh', '03_theh', '04_jeem', '05_hah', '06_khah', '07_dal', '08_thal', '09_reh', '10_zain', '11_seen', '12_sheen', '13_sad', '14_dad', '15_tah', '16_zah', '17_ain', '18_ghain', '19_feh', '20_qaf', '21_kaf', '22_lam', '23_meem', '24_noon', '25_heh', '26_waw', '27_yeh'] | train 896 | val 224
val accuracy 0.804 | balanced 0.804 | macro-F1 0.835
line 0: truth 'سلام عليكم'  read 'سلام عليدهم'
line 1: truth 'كتاب جديد'  read 'له تاب جديد'
line 2: truth 'مصر بلد جميل'  read 'مصر بلد جميل'
line 3: truth 'رسم حاسوب'  read 'رسم حاسوب'
{'samples': 4, 'char_accuracy': 0.8819444444444444, 'word_accuracy': 0.6666666666666666, 'line_exact_match': 0.5, 'predicted_words': 10, 'true_words': 9}
```

Files in [`outputs/`](outputs/): [`demo_log.txt`](outputs/demo_log.txt), [`run/report.json`](outputs/run/report.json), [`run/model.pt`](outputs/run/model.pt). Re-running `python demo.py` regenerates all of them.

### Limitations / next steps
Connected-component segmentation assumes **isolated letter forms** (as in
AHCD/Hijja and boxed forms). Cursive Arabic needs a segmentation-free model
(CRNN + CTC) trained on line images (e.g. KHATT): a good MSc-style extension.
