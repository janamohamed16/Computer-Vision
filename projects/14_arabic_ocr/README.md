# 14 · Arabic OCR Character / Word Classifier

Classical segmentation of Arabic characters followed by a CNN classifier,
then a full-word reader.

## Pipeline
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

## Run
```bash
python data.py ahcd ~/Downloads/ahcd -o data/ahcd
python train.py data/ahcd -o runs/ahcd --arch resnet18 --img-size 64 --epochs 10
python reader.py lines/ --model runs/ahcd/model.pt --truth truth.tsv
python demo.py      # font-rendered letters, ~30 s on CPU
```

## Results (synthetic data: a pipeline check, not a benchmark)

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

## Limitations / next steps
Connected-component segmentation assumes **isolated letter forms** (as in
AHCD/Hijja and boxed forms). Cursive Arabic needs a segmentation-free model
(CRNN + CTC) trained on line images (e.g. KHATT): a good MSc-style extension.
