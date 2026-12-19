# 08 · Photogrammetric Fruit & Produce Sizer

Measures fruit size from photos and grades the fruit (size class and
spoilage). Two parts:

* **Real data**: 6,010 photos of sapota fruit graded Large / Medium / Small /
  Spoiled by the dataset's authors (`sapota.py`). Size is measured from the
  segmented fruit and compared with learned graders.
* **Ripeness and days until spoiling** on 9,899 daily photos of 331
  avocados followed until they spoiled (`avocado.py`).
* **Metric sizing** with a printed marker for millimetres (`sizer.py`, tested
  on synthetic photos with exact ground truth, further down).

## Results on real photos (`sapota.py`)

**Data.** Sapota fruit dataset (Bhatt & Joshi 2025, *Data in Brief*, CC BY 4.0):
6,010 photos, 224x224, each fruit standing on a table in front of a wall, on
a fixed rig (same camera height and distance), so size in pixels stands for
real size. Each fruit was photographed several times, turned; the dataset
does not say which photos show the same fruit, so `get_data.py` groups
near-identical fruit crops (ResNet-18 embeddings, average-linkage clustering)
and splits **groups**, not photos: train 4,352 / val 806 / test 852 photos
(413 fruits in test).

**Measurement.** Otsu threshold on saturation (the background is grey, the
fruit is yellow-brown), largest blob, holes filled; then equivalent
diameter, ellipse axes, solidity, and skin colour / texture (Lab mean and
spread, dark-patch and brown fractions, edge density). Segmentation found
the fruit in all 6,010 photos.

| Test photos: fruit outline (red), fitted ellipse (green), true -> predicted grade | Measured diameter per grade (train) |
|---|---|
| <img src="outputs/sapota/examples.jpg" width="430"> | <img src="outputs/sapota/diameter_by_grade.png" width="430"> |

**Graders on the test split (852 photos, fruits never seen in training):**

| grader | accuracy | balanced acc. | macro-F1 |
|---|---|---|---|
| size rule (2 cut-offs on diameter) | 0.590 | 0.637 | 0.539 |
| spoilage detector + size rule | 0.865 | 0.860 | 0.858 |
| gradient boosting, 19 hand features | 0.965 | 0.962 | 0.963 |
| CNN (resnet18), full photo | 0.996 | 0.996 | 0.996 |
| CNN (resnet18), background hidden | 0.951 | 0.949 | 0.948 |

* **Size alone grades good fruit 84.5% right** (Small / Medium / Large) with
  two learned cut-offs, 45.8 px and
  57.8 px. Large is well separated; Small and
  Medium overlap (the histogram), and the Medium histogram has two peaks,
  which suggests it was shot in two sessions at slightly different camera
  distances. Without a size reference in each photo, that error cannot be
  removed. This is exactly why `sizer.py` uses a printed marker.
* **Spoilage is a colour / texture problem**, and easy: a logistic
  regression on the skin features finds spoiled fruit with AUC
  0.998 (sensitivity 0.992,
  specificity 0.961). Spoiled fruit
  is also smaller (it shrinks), so a size-only grader calls it "Small".
* **The 99.6% CNN is too good to be true.** A gradient-boosting model that
  sees *only the four background corners* (wall and table colour, no fruit at
  all) grades the test photos **97.7%** right: each grade
  was photographed in its own sessions, with its own lighting and backdrop.
  The full-photo CNN can read the grade off the background. Hiding the
  background (fixed 112 px window around the fruit, background set to grey,
  fruit scale unchanged) drops the CNN to **95.1%**, which is
  the honest number. The hand-feature model (96.5%) also measures fruit
  colour, which is partly confounded with the session lighting, so it is an
  upper bound too.
* Grouping matters less here (random split 98.0% vs grouped 96.5% for the
  feature model) than the background shortcut does.

| Full-photo CNN | Background-hidden CNN | Spoilage detector + size rule |
|---|---|---|
| <img src="outputs/sapota/cm_cnn.png" width="280"> | <img src="outputs/sapota/cm_cnn_masked.png" width="280"> | <img src="outputs/sapota/cm_cascade.png" width="280"> |

**Lesson for the capstone (and for any produce-grading data you collect):**
photograph all grades in the same sessions, mixed, with a size reference
in the frame; otherwise a model learns the session, not the fruit.

### Run
```bash
pip install -r requirements.txt
python get_data.py                                   # photos + fruit-grouped split
python sapota.py measure                             # segment + measure all photos
python sapota.py crops                               # background-hidden crops for the CNN
python train.py data/split.csv -o outputs/cnn        # full-photo CNN
python train.py data/split_masked.csv -o outputs/cnn_masked --img-size 112
python sapota.py eval -o outputs/sapota              # all graders, figures, results.md
python sapota.py photo.jpg                           # measurements of one photo
```
`outputs/cnn_masked/model.pt` is the background-hidden ResNet-18 (fp16).

## Ripeness and days until it spoils (`avocado.py`)

Sapota grades only say "spoiled" once it is too late. For selling or eating,
the useful question is *how many days are left*. Answering it needs fruits
that were followed until they spoiled, so this part uses a different fruit.

**Data.** "'Hass' Avocado Ripening Photographic Dataset" (Xavier, Rodrigues
& Silva 2024, Mendeley Data, CC BY 4.0, Hugging Face copy).

* Avocados were photographed **every day** (both sides) in a light box until
  they spoiled.
* Each photo is rated on a 5-stage ripening index: 1 underripe, 2 breaking,
  3 ripe, 4 ripe (last good day), 5 overripe.
* **Ground truth for "days left"** is the day the fruit was first rated
  overripe minus the day of the photo.

The Hugging Face copy has 9,899 of the 14,710 photos:

* all of the 10 °C cold-store group: 192 fruits, days 1–26;
* only the first 8 days of the 20 °C group;
* none of the room-temperature group (the original is behind a bot check).

So days-left is tested on the 10 °C fruits, and stage on all photos. The
split is **by fruit**: 83 test avocados, none of whose photos are used in
training. The two sides of a fruit on one day are averaged.

**A shortcut, removed first.** All fruits of one day were photographed in
the same light-box session. The light-box pixels alone (no fruit) tell the
day of the trial to about ±1.3 days, and so the days left (error 2.65 days),
without looking at the fruit at all. Before any feature is computed, the box
is therefore made neutral grey and painted out (`normalise()`), so only the
fruit is seen. This cost about 2 points of stage accuracy and 0.1 day of
error compared with the first, leaky run. The numbers below are without the
shortcut.

| Method | Stage right | Stage within 1 | Days-left error (mean) | Within 1 day | Within 2 days |
|---|---|---|---|---|---|
| Constant (median) | 25.5% | 58.8% | 5.53 d | 14% | 23% |
| Colour statistics of the fruit, gradient boosting | 71.5% | 97.9% | 2.44 d | 20% | 44% |
| ImageNet ResNet-50 features | 72.5% | 97.3% | 2.73 d | 22% | 41% |
| **Colour + CNN features** | **74.8%** | **98.4%** | **2.36 d** | 22% | 44% |
| Stage, then that stage's median days | 74.8% | 98.4% | 2.75 d | 31% | 51% |
| *Reference: the expert's TRUE stage, then median days* | – | – | *2.19 d* | *41%* | *63%* |
| *Reference: days since the trial began, no photo* | – | – | *2.10 d* | *25%* | *46%* |

Error by the fruit's true stage (10 °C test fruits, best model):

| Stage | Photos | True days left (10th–90th percentile) | Mean error | Within 2 days |
|---|---|---|---|---|
| 1 Underripe | 536 | 13–22 | 2.07 d | 49% |
| 2 Breaking | 226 | 9–16 | 2.38 d | 40% |
| 3 Ripe | 456 | 5–13 | 2.47 d | 45% |
| 4 Ripe, last good | 386 | 1–7 | 2.56 d | 39% |
| 5 Overripe | 77 | 0 | 2.74 d | 39% |

**What this shows**

* **Ripeness stage** is right 75% of the time and within one stage 98%.
  The stages are a human rating of a continuous change, so neighbouring
  stages overlap. Stage accuracy is 76% at 10 °C and 66% at 20 °C (only 8
  days of 20 °C were available to learn from).
* **Days left** is predicted to about ±2.4 days on average from one photo.
  That is close to two references that each know something the photo does
  not:
  * the expert's exact stage gives 2.19 days, because fruits at the same
    stage spoil at different speeds;
  * the date the fruit came in gives 2.10 days, because fruits of one
    harvest kept at 10 °C spoil at similar times.
  So a photo is about as good as knowing the delivery date, which a shop
  often does not know for a single fruit.
* The regressor beats the stage table on the mean error. The table is more
  often within 1–2 days but makes larger misses. A predicted stage 5 is
  forced to 0 days left.
* The numbers hold for fruit kept at 10 °C. Warmer storage ripens fruit
  faster, which a photo cannot show; that needs training data from each
  storage condition (the full Mendeley set has 20 °C and room temperature).

![days left](outputs/avocado/days_left_scatter.png)

![one fruit](outputs/avocado/one_fruit.jpg)

*One test avocado, day by day: true stage → predicted stage, and true vs
predicted days left.*

```bash
python get_data.py --avocado      # ~1 GB from Hugging Face
python avocado.py                 # ResNet-50 features cached on the first run (~15 min on 4 CPU cores)
```

## Metric sizing with a marker (`sizer.py`, synthetic test)

### Pipeline (`sizer.py`)
1. **Camera calibration** (once): chessboard photos → intrinsics and lens
   distortion (`python sizer.py calibrate "calib/*.jpg"`), used to undistort.
2. A printed **ArUco marker of known size** lies on the table: its corners
   give the plane homography image → millimetres.
3. The photo is warped to a **metric top-down view** (4 px/mm).
4. **Segmentation**: Otsu on saturation → morphology → **GrabCut** refinement;
   blobs touching the edge of the photographed area are discarded.
5. Per item: length / width (fitted ellipse), area, equivalent diameter.
6. Stretch goal: **ripeness grade** from the circular-mean hue
   (tomato colour stages; edit `RIPENESS` for dates, mangoes, ...).

### Run
```bash
python sizer.py calibrate "calib/*.jpg" --cols 9 --rows 6 --square-mm 25 --out camera.json
python sizer.py measure photo.jpg --marker-mm 50 --camera camera.json -o outputs/
python demo.py
```

### Results (synthetic data)

5 items (tomatoes and dates) photographed at an angle: lengths within
0.6 mm and widths within 1 mm of the truth.

| Input | Measured items |
|---|---|
| <img src="outputs/sample_photo.jpg" width="420"> | <img src="outputs/sample_measured.jpg" width="420"> |

Console output of `python demo.py`:

```text
found 5 items (truth 5)
   62.5 x  58.2 mm  red (ripe)
   55.1 x  52.5 mm  light red / pink
   48.0 x  45.9 mm  green (unripe)
   39.5 x  21.4 mm  red (ripe)
   37.5 x  20.4 mm  red (ripe)
truth: [(62, 58), (55, 52), (48, 46), (40, 22), (38, 21)]
```

Files in [`outputs/`](outputs/): [`demo_log.txt`](outputs/demo_log.txt). Re-running `python demo.py` regenerates all of them.

### Notes and your data
The plane homography is exact for points **on** the table. The silhouette
of a round fruit sits at its widest height above the table, so a camera at an
angle overestimates slightly: shoot from as high and as straight-down as
possible and report the error vs caliper measurements (that comparison is
the core result table). Photograph produce next to the marker on a plain,
low-saturation surface (white paper or grey card).
