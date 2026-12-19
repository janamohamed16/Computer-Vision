# 09 · Pilgrim ID & Luggage-Tag Rectifier

Rectifies and cleans photos of ID cards and luggage tags taken in harsh,
uneven outdoor light (Hajj/Umrah logistics), so the text becomes readable.

## Results on real ID photos (MIDV-2020, `benchmark.py`)

**Data.** "MIDV-DoB mini", a public subset of MIDV-2020 (Smart Engines, 2022):
mock identity documents of **31 types** (ID cards, passports, driving
licences from many countries) with generated faces and data. Every photo has
the 4 card corners and the printed date of birth labelled.

* `distortion`: 184 phone photos at strong angles, in the hand or on a table,
  with glare and blur.
* `lightning`: 92 photos under poor or harsh light (very dark rooms, lamp
  glare, colour casts), the case this project is about.

Nothing is trained, so all 276 photos are test photos.

**What is measured.**

1. Card corners: error as % of the card diagonal, and quad IoU against the
   labelled corners.
2. Date-of-birth OCR: the card is rectified, the date box is cropped (its
   place is known from the card type's template) and Tesseract reads it. We
   score the digit accuracy (1 - edit distance) and the exact match.
3. OCR is run twice, once on our detected corners and once on the labelled
   corners. The second run separates the corner step from the ISP step.

#### Corner detection

| photos | corners | n | median corner error | within 2 % of diagonal | within 5 % | IoU > 0.9 | mean IoU |
|---|---|---|---|---|---|---|---|
| distortion | classical | 184 | 96.25 % | 9.2% | 15.2% | 17.4% | 0.364 |
| distortion | learned (01 segnet) | 184 | 2.89 % | 31.5% | 78.3% | 90.2% | 0.940 |
| lightning | classical | 92 | 39.68 % | 5.4% | 10.9% | 22.8% | 0.567 |
| lightning | learned (01 segnet) | 92 | 1.31 % | 82.6% | 100.0% | 100.0% | 0.975 |
| all | classical | 276 | 82.27 % | 8.0% | 13.8% | 19.2% | 0.431 |
| all | learned (01 segnet) | 276 | 2.05 % | 48.6% | 85.5% | 93.5% | 0.952 |

#### Date-of-birth OCR (Tesseract): digit accuracy / exact date

| photos | corners | raw | ISP (WB + flatten + CLAHE) | ISP + binarise |
|---|---|---|---|---|
| distortion | classical | 13.6% / 10.9% | 13.4% / 9.8% | 12.5% / 7.6% |
| distortion | learned (01 segnet) | 59.9% / 40.8% | 61.6% / 39.1% | 63.9% / 35.9% |
| distortion | ground truth | 79.9% / 58.2% | 83.2% / 62.0% | 78.0% / 48.9% |
| lightning | classical | 7.5% / 3.3% | 10.2% / 3.3% | 8.0% / 1.1% |
| lightning | learned (01 segnet) | 34.4% / 15.2% | 36.3% / 14.1% | 29.3% / 6.5% |
| lightning | ground truth | 33.4% / 15.2% | 37.1% / 16.3% | 30.3% / 6.5% |
| all | classical | 11.6% / 8.3% | 12.3% / 7.6% | 11.0% / 5.4% |
| all | learned (01 segnet) | 51.4% / 32.2% | 53.1% / 30.8% | 52.3% / 26.1% |
| all | ground truth | 64.4% / 43.8% | 67.9% / 46.7% | 62.1% / 34.8% |

Harsh-light photos: the detected card (green), the raw rectified card and the
card after the ISP stage, with what Tesseract read:

<img src="outputs/bench/lightning_examples.jpg" width="700">

**Findings**

* **The ISP stage helps, but only a little.** With the true corners, white
  balance plus illumination flattening plus CLAHE raises the digit accuracy
  from 64.4% to 67.9%, and exact dates from 43.8% to 46.7%. On the
  harsh-light photos it goes from 33.4% to 37.1%. Adding binarisation makes
  things worse everywhere: Otsu breaks the thin strokes of small,
  low-contrast print.
* **Bad light costs far more than geometry.** With true corners, the
  `distortion` photos reach 83% digit accuracy but the `lightning` photos only
  37%. In the dark photos the date is a few pixels high and blurred by noise
  reduction, and no global correction brings that detail back (see the
  examples above).
* **The classical corner detector is the weak link on real photos.** Only 8%
  of photos have corners within 2% of the diagonal, against under 1 px error
  on the synthetic set. Hands, table edges, the photo page of a passport and
  background objects give stronger straight edges than the card border, so
  the largest edge-supported quad is often the wrong object. With those
  corners the date is read on only 12% of digits.
* **Learned corners close most of the gap.** Project 01's segmentation
  network gives corners for these same photos, each predicted by a model
  that never saw the photo or its document type (out-of-fold, see
  [01](../01_document_scanner)). It puts 86% of the cards within 5% (classical
  14%), and the date digit accuracy rises from 12% to 53%, against 68% with
  perfect corners. In the dark `lightning` photos, learned corners are as
  good as the true ones for OCR. The rest of the gap is in strong
  perspective (`distortion`), where a corner a few pixels off shifts the
  small date box.
* **Tesseract is the ceiling.** Even with true corners and the ISP, fewer
  than half of the dates are exact. A digit recogniser trained on card fonts
  would read noticeably better than generic Tesseract.

```bash
pip install -r requirements.txt     # plus the tesseract-ocr system package
python get_data.py                  # MIDV-DoB mini -> data/midv
python benchmark.py -o outputs/bench --quads ../01_document_scanner/outputs/bench/oof_quads.json
```

## Synthetic cards (`rectifier.py`)

### Pipeline (`rectifier.py`)
1. **Card detection + homography** (shared with project 01): the largest
   edge-supported quad, which still finds the whole card when a hard shadow
   cuts across it; output fixed to the ISO ID-1 aspect (`--aspect`).
2. ISP-style correction:
   * **white balance**: shades-of-grey (default), grey-world or white-patch;
   * **illumination flattening**: closing (removes text) + median filter
     gives the paper illumination, divided out (single-scale Retinex, keeps
     shadow edges sharp so they cancel cleanly);
   * **CLAHE** on the L channel.
3. Denoise + adaptive threshold for a binary version.
4. Stretch goal: **Tesseract OCR** before/after with character accuracy
   (`1 - CER`); without Tesseract, a text-mask IoU readability score is reported.

### Run
```bash
python rectifier.py photo.jpg -o outputs/ --ocr --truth "TAG NO: 4418 2093 77"
python rectifier.py photos/ -o outputs/ --lang eng+ara --ocr
python demo.py
```
Every stage is saved (`_input`, `_white_balance`, `_flattened`, `_clahe`, `_binary`).

### Results (synthetic data)

3 cards with a hard diagonal shadow, warm/blue colour casts and sun glare:
corner error < 1 px; text-mask IoU 0.25-0.29 with Otsu on the raw
rectified card → 0.82-0.84 after correction.

| Input photo | Rectified card |
|---|---|
| <img src="outputs/card_0_photo.jpg" width="420"> | <img src="outputs/card_0_input.png" width="420"> |

| After shadow and colour correction | Binarised text |
|---|---|
| <img src="outputs/card_0_clahe.png" width="420"> | <img src="outputs/card_0_binary.png" width="420"> |

Console output of `python demo.py`:

```text
card 0: corner error 0.9px, text IoU before 0.29 -> after 0.83
card 1: corner error 0.7px, text IoU before 0.25 -> after 0.84
card 2: corner error 0.8px, text IoU before 0.29 -> after 0.82
```

Files in [`outputs/`](outputs/): [`demo_log.txt`](outputs/demo_log.txt). Re-running `python demo.py` regenerates all of them.

### Your data
Photograph ID-style cards and luggage tags outdoors at midday, half in
shadow, at angles. Install Tesseract (`apt install tesseract-ocr
tesseract-ocr-ara`) and report character accuracy before vs after each
stage (an ablation table: rectification only, + WB, + flattening, + CLAHE).
