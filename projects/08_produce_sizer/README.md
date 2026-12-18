# 08 · Photogrammetric Fruit & Produce Sizer

Measures real-world size of fruit and vegetables from one calibrated photo,
for quality grading.

## Pipeline (`sizer.py`)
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

## Run
```bash
python sizer.py calibrate "calib/*.jpg" --cols 9 --rows 6 --square-mm 25 --out camera.json
python sizer.py measure photo.jpg --marker-mm 50 --camera camera.json -o outputs/
python demo.py
```

## Results (synthetic data)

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

## Notes and your data
The plane homography is exact for points **on** the table. The silhouette
of a round fruit sits at its widest height above the table, so a camera at an
angle overestimates slightly: shoot from as high and as straight-down as
possible and report the error vs caliper measurements (that comparison is
the core result table). Photograph produce next to the marker on a plain,
low-saturation surface (white paper or grey card).
