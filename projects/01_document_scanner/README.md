# 01 · Automatic Document & ID Scanner

Turns an angled phone photo of a page or ID card into a flat, clean scan (the
"CamScanner problem").

## Results on real phone photos (MIDV-2020 + MIDV-500)

**Data.** 573 phone photos of identity documents, all with the 4 document
corners labelled (`get_data.py`):

* **MIDV-2020 "DoB mini"**: 276 photos of 31 mock document types (ID cards,
  passports, driving licences), either held at strong angles
  (`distortion`) or in poor or harsh light (`lightning`);
* **MIDV-500**: 297 frames of one ID card filmed by two phones on a table, on
  a keyboard, held in the hand, on a cluttered desk and partly outside the
  frame.

**Methods** (`benchmark.py`):

* `contour`: the largest 4-sided contour of the Canny edges (the brief's
  baseline);
* `hough`: intersections of the 4 dominant Hough lines (the stretch goal);
* `combined`: `scanner.py`'s classical default, which keeps the best of a
  paper mask, the contour and Hough, plus sub-pixel refinement;
* `learned` (`segnet.py`): an **LR-ASPP MobileNet-V3** segmentation network
  (ImageNet backbone) fine-tuned to mark the document, with the quad fitted
  to the mask (a line per side, corners at their intersections, so a corner
  can lie outside the frame).

The network is scored with **5-fold grouped cross-validation**: no document
type (MIDV-2020) and no recording clip (MIDV-500) is in both train and test,
and every photo is predicted by a model that never saw it. A corner error
under about 2% of the document diagonal gives a clean scan.

| photos | n | contour: within 2 % / 5 % | hough: within 2 % / 5 % | combined: within 2 % / 5 % | learned: within 2 % / 5 % | learned: median error | learned: mean IoU |
|---|---|---|---|---|---|---|---|
| MIDV-2020 / distortion | 184 | 4% / 12% | 9% / 10% | 10% / 16% | 34% / 82% | 2.72 % | 0.944 |
| MIDV-2020 / lightning | 92 | 1% / 10% | 5% / 11% | 5% / 11% | 83% / 100% | 1.31 % | 0.975 |
| MIDV-500 / table | 60 | 35% / 35% | 43% / 43% | 45% / 50% | 100% / 100% | 1.14 % | 0.976 |
| MIDV-500 / keyboard | 58 | 21% / 57% | 0% / 0% | 14% / 34% | 83% / 100% | 1.65 % | 0.965 |
| MIDV-500 / in hand | 60 | 0% / 7% | 28% / 28% | 28% / 28% | 68% / 93% | 1.40 % | 0.958 |
| MIDV-500 / clutter | 59 | 0% / 0% | 0% / 0% | 0% / 0% | 39% / 73% | 3.18 % | 0.957 |
| MIDV-500 / partly outside | 60 | 0% / 0% | 0% / 0% | 0% / 0% | 48% / 87% | 2.12 % | 0.958 |
| all, except partly outside | 513 | 8% / 18% | 12% / 14% | 15% / 21% | 60% / 90% | 1.67 % | 0.959 |

| all 513 photos (except partly outside) | median corner error | mean IoU | time per photo (CPU) |
|---|---|---|---|
| contour | 100% (wrong object) | 0.20 | 5 ms |
| hough | 97% | 0.32 | 17 ms |
| combined | 74% | 0.46 | 20 ms |
| **learned** | **1.7%** | **0.96** | 27 ms |

Ground truth (green), classical `combined` (red), learned (blue), and the
scan rectified with the learned corners:

<img src="outputs/bench/examples.jpg" width="900">

**Findings**

* **Classical corner finders fail on real photos.** They work on a document
  lying on a plain table (MIDV-500 `table`: 45% within 2%), but almost
  never in the hand, on clutter, on a keyboard or in the dark. The strongest
  straight edges there belong to the table, the keyboard, a hand or the
  photo page, and the "largest quad" is the wrong object. With no good quad
  they return the whole frame, so the median error is close to 100%.
* **A small learned segmenter solves most of it**: 60% of photos within 2%
  and 90% within 5%, in 27 ms on a CPU, after training on only about 450
  photos per fold. It is best in the dark (`lightning`: 100% within 5%),
  where edges are weakest but the card is still a bright, textured region.
* **Where the learned model is weakest.** Cluttered desks (73% within 5%)
  have objects with card-like colours. In strong perspective (`distortion`,
  82%) the far corners are small and blurred at network resolution. Fitting
  lines to the mask is what makes documents partly outside the picture work
  (87% within 5%), because the corners are extrapolated.
* Project 09 uses these out-of-fold corners for its date-of-birth OCR test.

`scanner.py` uses the learned detector by default when `outputs/segnet.pt`
exists (`segnet.py fit` trains it on all 573 photos), and falls back to
the classical one otherwise (`--detector classical`).

```bash
pip install -r requirements.txt
python get_data.py                      # MIDV-2020 DoB-mini + MIDV-500 -> data/midv
python segnet.py cv --epochs 20         # 5-fold out-of-fold corners -> runs/segnet/oof_quads.json (~70 min CPU)
python benchmark.py -o outputs/bench    # all methods on the 573 photos
python segnet.py fit --epochs 20 -o outputs   # final model -> outputs/segnet.pt
python scanner.py photo.jpg -o out/
```

## Synthetic pages (pipeline check)

### Pipeline
1. **Corner detection** (`cvcommon/docquad.py`): candidate quadrilaterals from
   (a) a bright-paper mask, (b) Canny edges + `approxPolyDP`, and
   (c) **Hough-line intersections** of the four page edges (stretch goal:
   no clicks needed). The largest candidate that is well supported by image
   edges wins, which keeps working when a shadow cuts across the page.
2. Sub-pixel corner refinement.
3. **Homography** from the 4 corners to a rectangle, `warpPerspective`.
4. **Adaptive threshold** (Gaussian, after a bilateral filter) for the
   black-and-white "scanned" look.
5. **Batch mode → PDF**; searchable (text layer) when Tesseract + `pypdf` are installed.

### Run
```bash
python demo.py                                   # synthetic pages -> outputs/
python scanner.py photo.jpg -o out/
python scanner.py photos/ -o out/ --pdf notes.pdf  # batch + PDF
python scanner.py id.jpg --aspect 0.63 --color     # ID-1 card, keep colour
```
`--aspect` fixes the output shape (A4 = 1.414, ID card = 0.63); without it
the size is estimated from the quad, which is only approximate under strong
perspective.

### Results (synthetic data)

3 perspective photos with lighting gradient and noise: corner error ≤ 1 px
(see `demo.py`, `tests/test_tier1.py`).

| Input photo | Detected corners |
|---|---|
| <img src="outputs/sample_0_photo.jpg" width="420"> | <img src="outputs/sample_0_corners.jpg" width="420"> |

| Rectified scan |
|---|
| <img src="outputs/sample_0_scan.png" width="420"> |

Console output of `python demo.py`:

```text
sample 0: method=contour  max corner error=0.9px
sample 1: method=contour  max corner error=0.9px
sample 2: method=contour  max corner error=1.0px
PDF (image-only) -> outputs/scans.pdf
```

Files in [`outputs/`](outputs/): [`demo_log.txt`](outputs/demo_log.txt), [`scans.pdf`](outputs/scans.pdf). Re-running `python demo.py` regenerates all of them.

### Your data
Capture 30-50 photos of pages / cards at varied angles, backgrounds and
lighting (desk lamp, window light, dark table, wooden table). Report the
corner-detection success rate per condition and show failure cases
(low contrast page-on-white-desk is the classic one: use `--corners` clicks
or a darker background).
For searchable Arabic PDFs install `tesseract-ocr` + `tesseract-ocr-ara`
and `pip install pytesseract pypdf`.
