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

## Spotting fake and foreign coins (`fakes.py`)

A counter that only knows 8 coins will still call a foreign coin or a
counterfeit "50 cent", and the usual guard (a low classifier confidence)
barely helps. `fakes.py` gives every coin a **strangeness score** and sets
coins with a high score aside for a person to check. Each coin is compared
with the training coins of the class it was named as:

* **design**: a ResNet-18 fine-tuned on *greyscale* crops, so it learns the
  relief, numerals and stars and not the colour. Score = distance to the 5
  closest training coins of that class. (Bonus: this CNN names the
  denomination of **84.5%** of the test coins, against 63% for the Faster
  R-CNN above.)
* **colour**: the metal colour (Lab a\*, b\* of the inner disc) against that
  class. Each phone has its own white balance, so the colour is judged
  *relative to the other coins in the same photo*. In a first run without
  this step, the colour check caught only 0–15% of the plated and foreign
  coins.
* **size**: the diameter relative to the other coins in the photo.
* **combined**: the larger of the design and colour scores.

**Data.** Genuine coins are the 220 test coins of the Eurocoin groups never
used for training (gp1, gp7). There are three kinds of odd coins:

* **Foreign:** 396 real Indonesian rupiah coins (IDR 100/200/500/1000, IDR
  Coins Dataset on Hugging Face, MIT). Caveat: these come from another
  camera and background, which makes them easier to separate.
* **Unseen euro:** each denomination in turn is left out of training and
  must be flagged. These are the same phones and backgrounds, so it is the
  hardest case.
* **Counterfeits:** made from the real test coins:
  * a copper coin plated to the colour of that photo's gold coins, and the
    reverse;
  * nickel-plated (no colour);
  * a 20° hue shift;
  * a cast copy (soft relief);
  * a coin 10% too big or too small.

Thresholds are set on the training groups only (each group scored by a
model trained on the others) to flag 5% of genuine coins. On the test
groups they flag 0.5–3.6% of genuine coins.

| Odd coins | Classifier confidence (usual guard) | Design | Colour | Size | Combined |
|---|---|---|---|---|---|
| Foreign: Indonesian rupiah (396) | 19% (0.82) | 6% (0.85) | **83% (0.97)** | – | 49% (0.97) |
| Unseen euro denomination (mean of 8)* | 21% (0.76) | 21% (0.76) | 13% (0.56) | **31% (0.81)** | 15% (0.69) |
| Copper coin plated gold (81) | 1% (0.58) | 1% (0.57) | 15% (0.90) | 0% (0.48) | 5% (0.90) |
| Gold coin plated copper (96) | 1% (0.51) | 2% (0.52) | 1% (0.77) | 8% (0.53) | 1% (0.76) |
| Nickel-plated (220) | 0% (0.50) | 1% (0.50) | **63% (0.92)** | 4% (0.50) | 44% (0.92) |
| Hue shifted 20° (220) | 0% (0.50) | 1% (0.50) | **66% (0.91)** | 4% (0.49) | 57% (0.91) |
| Cast copy, soft relief (220) | 10% (0.85) | 17% (**0.96**) | 19% (0.75) | 6% (0.68) | 13% (0.89) |
| 10% too big (220) | 0% (0.50) | 1% (0.50) | 4% (0.50) | 8% (0.76) | 2% (0.50) |
| 10% too small (220) | 0% (0.50) | 1% (0.50) | 4% (0.50) | 2% (0.74) | 2% (0.50) |

Each cell is the share of odd coins caught, with the AUROC in brackets
(1.0 = perfect ranking, 0.5 = chance). \*For the unseen-euro test, the
threshold flags 5% of the known test coins, because calibrating each of
the 8 left-out models on folds would take 8× longer.

**What this shows**

* The usual guard, low classifier confidence, misses nearly everything. A
  model is confidently wrong on coins it has never seen.
* **Colour is the strongest single check.** It catches 83% of real
  foreign coins (their aluminium and nickel are unlike any euro metal) and
  about two thirds of nickel-plated or off-colour fakes. It needs genuine
  coins in the same photo to judge the white balance.
* **Plating one euro metal to look like another** is ranked well (AUROC
  0.77–0.90) but rarely crosses the strict threshold. Copper and "Nordic
  gold" differ by only about 10 a\* units, close to the spread between
  phones.
* **Cast copies** are found by the design score (AUROC 0.96), but only
  17% cross the strict threshold, because blurry genuine photos look
  similar.
* **A coin 10% too big or small cannot be caught here**, because the
  photos have no scale. In euro coins 10% is about the gap between two
  denominations, so a wrong-size fake just looks like its neighbour. The
  Egyptian version below measures diameters in mm against a printed
  marker, which is what this check needs.
* A **new euro denomination** is the hardest case (15–31% caught):
  different euro coins share metals and layout.

![fake examples](outputs/fakes/fakes_examples.jpg)

*Rows: genuine test coins; copper coins plated gold; gold coins plated
copper; nickel-plated; cast copies; rupiah (4 most and 4 least strange).*

```bash
python get_data.py --foreign      # adds the rupiah coins (285 MB)
python fakes.py                   # about 25 min on 4 CPU cores (14 short CNN trainings)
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
