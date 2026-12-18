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

## Synthetic results (pipeline check only)
Small CNN on font-rendered letters (40 per class): 80 % letter accuracy;
4 test lines read with 88 % character accuracy and 67 % word accuracy.
Most word errors come from a single wrong letter, and kaf (ك) is sometimes
split in two by segmentation: both show why word accuracy is much lower than
character accuracy (the point the stretch goal makes).

## Limitations / next steps
Connected-component segmentation assumes **isolated letter forms** (as in
AHCD/Hijja and boxed forms). Cursive Arabic needs a segmentation-free model
(CRNN + CTC) trained on line images (e.g. KHATT): a good MSc-style extension.
