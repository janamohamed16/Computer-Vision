# 08 · Photogrammetric Fruit & Produce Sizer

Measures fruit size from photos and grades the fruit (size class and
spoilage). Two parts:

* **Real data**: 6,010 photos of sapota fruit graded Large / Medium / Small /
  Spoiled by the dataset's authors (`sapota.py`). Size is measured from the
  segmented fruit and compared with learned graders.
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
