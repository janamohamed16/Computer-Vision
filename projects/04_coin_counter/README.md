# 04 · Coin Counter & Sorter (Egyptian and euro coins)

Counts coins in a photo and adds up their value. The method is tested on
**real phone photos of euro coins** (`eurocoins.py`: 96 photos, 911
labelled coins, 8 denominations), because no labelled set of Egyptian coin
photos is public; the Egyptian version with a printed scale marker
(`coins.py`) is tested on generated photos further down.

## Results on real photos (`eurocoins.py`)

**Data.** Eurocoin Vision Dataset (Hugging Face, MIT licence): coins
scattered on desks, wood, cloth, coloured paper, shot by 7 people with
their own phones, often tilted, with reflections and touching coins. There
is no scale reference in the photos. In two groups the published boxes are
stored in the wrong frame for EXIF-rotated photos; `load()` corrects them.
**Test = two whole photo groups** (gp1, gp7: 26 photos, 220 coins); the
other 70 photos (691 coins) train and tune. So the test photos come from
photographers, phones and tables the models never saw.

**Methods.** `hough`: OpenCV HoughCircles (gradient-ALT), radius range
relative to the photo, threshold tuned on the training photos; counts only.
`Faster R-CNN`: MobileNet-V3 FPN, COCO-pretrained, fine-tuned 24 epochs on
the 70 training photos (CPU, 30 min) to find and name the 8 coins.
`+ size-aware relabel`: the same boxes, re-named by a logistic regression on
the coin's ImageNet ResNet-18 features plus its diameter relative to the
other coins in the photo.

Test: 26 photos, 220 coins from groups gp1, gp7 (never seen in training).

| method | precision | recall | count error / photo | count exact | denomination correct | value error (EUR) / photo | total exact |
|---|---|---|---|---|---|---|---|
| Hough circles | 86.3% | 100.0% | 1.35 | 27% | - | - | - |
| Faster R-CNN | 96.1% | 90.0% | 0.92 | 42% | 63.1% | 0.71 | 0% |
| Faster R-CNN + size-aware relabel | 96.1% | 90.0% | 0.92 | 42% | 61.1% | 1.02 | 0% |

Denomination from the labelled boxes (no detection errors): appearance only 53.2%, appearance + relative size 61.8%; metal family (copper / gold / bimetal) right 93.6%, denomination right when the family is right 66.0%.

Test photos. Left: Hough circles (red) vs labelled coins (green). Right: Faster R-CNN boxes with the size-aware denomination.

<img src="outputs/euro/example_0.jpg" width="820">
<img src="outputs/euro/example_1.jpg" width="820">
<img src="outputs/euro/example_2.jpg" width="820">

<img src="outputs/euro/confusion_denomination.png" width="420">

**Findings**

* **Counting works; valuing does not (yet).** Hough finds every coin
  (recall 100%) but adds false circles, mostly the inner ring of 1 and 2
  euro coins and the rim of tilted coins (precision 86%). The fine-tuned
  detector is cleaner (96% precision, 90% recall) and gets the exact count
  on 42% of photos (Hough 27%).
* **Denomination is the hard part: 62 to 63% of coins named correctly**,
  so no test photo gets its total exactly right. The metal family
  (copper / gold / bimetal) is right 94% of the time;
  within a family the coins differ mainly in size (1 / 2 / 5 cent are
  16.3 / 18.8 / 21.3 mm), and without a scale reference only *relative* size
  is available. Adding it raised accuracy from 53% to 62%, but a photo with
  only two coins of one family says little about which they are.
* **What would fix it**: a reference of known size in the frame (the
  ArUco marker of `coins.py`; then 1, 2, 5 cent differ by 2.5 mm, many
  pixels), or reading the number on the coin face (a classifier on large,
  sharp crops; 70 training photos are far too few for that).
* The detector is trained on 70 photos; with a few hundred photos per phone
  setup, detection should approach 99% (the coin is a simple object), while
  denomination needs the scale reference above.

```bash
pip install -r requirements.txt
python get_data.py                                   # 96 photos, 380 MB
python eurocoins.py train -o runs/frcnn              # ~30 min on 2 CPU cores
python eurocoins.py eval --model runs/frcnn/model.pt -o outputs/euro   # or the committed outputs/euro/frcnn.pt (fp16)
```

## Egyptian coins with a scale marker (`coins.py`, generated photos)

### Pipeline (`coins.py`)
1. **Scale calibration** from a reference object: a printed ArUco marker
   (4x4_50) of known size in the frame, or a known px/mm.
2. Gaussian blur → **HoughCircles**, restricted to plausible coin radii.
3. Sub-pixel radius refinement along 72 radial rays.
4. **Diameter binning** to the nearest denomination.
5. **Colour check** (stretch goal): gold / silver / bimetal (silver centre with a
   gold ring) from the centre and ring hue/saturation, used to separate
   similar sizes.
6. Count per denomination and the total in EGP.

> The diameters in `COINS` (1 EGP 25 mm, 50 pt 23 mm, 25 pt 21 mm,
> 10 pt 19 mm) are nominal values for the current series. **Measure your own
> coins with calipers and edit the table**: older series differ.

### Run
```bash
python demo.py
python ../12_ar_exhibit_guide/ar_guide.py markers --ids 0 --mm 40 -o printable/   # printable marker
python coins.py photo.jpg --marker-mm 40 -o outputs/annotated.jpg --json outputs/coins.json
```
Print `printable/marker_0.png` at 100 % so that the black square measures exactly what you pass
as `--marker-mm` (measure it after printing).

### Results (synthetic data)

12 coins, 4 denominations: scale 7.99 px/mm (true 8.00), all coins
classified correctly, total 5.55 EGP exact.

| Input | Detected and valued coins |
|---|---|
| <img src="outputs/sample_coins.jpg" width="420"> | <img src="outputs/sample_coins_annotated.jpg" width="420"> |

Console output of `python demo.py`:

```text
scale 7.99 px/mm (true 8.00)
detected 12 coins, total 5.55 EGP (truth: 12 coins, 5.55 EGP)
detected: {'1 EGP': 3, '50 pt': 3, '25 pt': 3, '10 pt': 3}
truth:    {'1 EGP': 3, '50 pt': 3, '25 pt': 3, '10 pt': 3}
```

Files in [`outputs/`](outputs/): [`demo_log.txt`](outputs/demo_log.txt). Re-running `python demo.py` regenerates all of them.

### Your data
Photograph coins on a plain, contrasting background from straight above
(perspective changes apparent size), with the marker in the frame. Vary the
counts, touching coins and lighting. Report count accuracy, per-denomination
confusion and the total-value error; show what the colour check fixes.
