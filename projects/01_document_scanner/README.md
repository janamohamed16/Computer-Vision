# 01 · Automatic Document & ID Scanner

Turns an angled phone photo of a page or ID card into a flat, clean scan (the
"CamScanner problem").

## Pipeline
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

## Run
```bash
python demo.py                                   # synthetic pages -> outputs/
python scanner.py photo.jpg -o out/
python scanner.py photos/ -o out/ --pdf notes.pdf  # batch + PDF
python scanner.py id.jpg --aspect 0.63 --color     # ID-1 card, keep colour
```
`--aspect` fixes the output shape (A4 = 1.414, ID card = 0.63); without it
the size is estimated from the quad, which is only approximate under strong
perspective.

## Results (synthetic data)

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

## Your data
Capture 30-50 photos of pages / cards at varied angles, backgrounds and
lighting (desk lamp, window light, dark table, wooden table). Report the
corner-detection success rate per condition and show failure cases
(low contrast page-on-white-desk is the classic one: use `--corners` clicks
or a darker background).
For searchable Arabic PDFs install `tesseract-ocr` + `tesseract-ocr-ara`
and `pip install pytesseract pypdf`.
