# 09 · Pilgrim ID & Luggage-Tag Rectifier

Rectifies and cleans photos of ID cards and luggage tags taken in harsh,
uneven outdoor light (Hajj/Umrah logistics), so the text becomes readable.

## Pipeline (`rectifier.py`)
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

## Run
```bash
python rectifier.py photo.jpg -o outputs/ --ocr --truth "TAG NO: 4418 2093 77"
python rectifier.py photos/ -o outputs/ --lang eng+ara --ocr
python demo.py
```
Every stage is saved (`_input`, `_white_balance`, `_flattened`, `_clahe`, `_binary`).

## Results (synthetic data)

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

## Your data
Photograph ID-style cards and luggage tags outdoors at midday, half in
shadow, at angles. Install Tesseract (`apt install tesseract-ocr
tesseract-ocr-ara`) and report character accuracy before vs after each
stage (an ablation table: rectification only, + WB, + flattening, + CLAHE).
