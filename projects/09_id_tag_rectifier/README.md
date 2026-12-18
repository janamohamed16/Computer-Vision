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

## Synthetic results
3 cards with a hard diagonal shadow, warm/blue colour casts and sun glare:
corner error < 1 px; text-mask IoU 0.25-0.29 with Otsu on the raw
rectified card → 0.82-0.84 after correction.

## Your data
Photograph ID-style cards and luggage tags outdoors at midday, half in
shadow, at angles. Install Tesseract (`apt install tesseract-ocr
tesseract-ocr-ara`) and report character accuracy before vs after each
stage (an ablation table: rectification only, + WB, + flattening, + CLAHE).
