# 12 · AR Museum & Campus Exhibit Guide

Point a camera at a printed marker next to an exhibit or building and an
information card appears, anchored to the marker in 3D.

The AR card is only as steady as the marker pose, and the pose is only as
good as the four marker corners. So the main evaluation measures **how
accurately markers are located**, on the standard benchmark for it.

## Results: marker localisation accuracy (`apriltag_eval.py`)

**Data.** ICRA 2020 AprilTag benchmark (Kallwies, Forkel & Wuensche): a
board of 154 AprilTags (36h11, 13 cm) rendered by an exact pinhole camera
(f = 1130 px, 2448 x 2048) with the true position of every corner. Rendered
images are the only way to get exact sub-pixel ground truth; the authors use
them for the same reason. Two scenarios:

* **forward**: 50 frames, the camera drives from 18 m to 2 m (tag side 8 to 75 px)
* **circle**: 89 frames, the camera circles the board at 3 m, viewing angle -90 to 90 deg

**Compared.** OpenCV's ArUco detector (the one `ar_guide.py` uses) with its
four corner refinements, and the original AprilTag 3 C library. The pose of
each tag is computed with `solvePnP(IPPE_SQUARE)` from the detected corners
and compared with the pose from the true corners.

#### circle (89 frames, 13702 tag views)

| detector | detected | corner err. mean / median / p95 (px) | position err. median | rotation err. median / p95 | s / frame |
|---|---|---|---|---|---|
| apriltag3 | 84.8% | 0.162 / 0.152 / 0.252 | 2.8 mm (0.09 %) | 0.40 / 1.55 deg | 0.16 |
| opencv-apriltag | 71.5% | 0.317 / 0.311 / 0.503 | 6.8 mm (0.24 %) | 0.69 / 6.79 deg | 0.28 |
| opencv-contour | 80.6% | 0.734 / 0.720 / 1.031 | 54.6 mm (1.83 %) | 0.84 / 5.48 deg | 0.03 |
| opencv-none | 80.6% | 0.617 / 0.608 / 0.847 | 35.0 mm (1.20 %) | 1.13 / 18.91 deg | 0.03 |
| opencv-subpix | 80.6% | 0.317 / 0.256 / 0.625 | 17.6 mm (0.59 %) | 0.45 / 1.77 deg | 0.03 |

Same circle tags for every detector (only tag views all detectors found):

| detector | corner err. median (px) | position err. median | rotation err. median / p95 |
|---|---|---|---|
| apriltag3 | 0.150 | 2.7 mm (0.09 %) | 0.40 / 1.72 deg |
| opencv-apriltag | 0.311 | 6.8 mm (0.24 %) | 0.70 / 7.02 deg |
| opencv-contour | 0.720 | 51.5 mm (1.75 %) | 0.84 / 6.33 deg |
| opencv-none | 0.609 | 32.9 mm (1.15 %) | 1.18 / 22.66 deg |
| opencv-subpix | 0.245 | 16.4 mm (0.56 %) | 0.42 / 1.73 deg |

#### forward (50 frames, 7700 tag views)

| detector | detected | corner err. mean / median / p95 (px) | position err. median | rotation err. median / p95 | s / frame |
|---|---|---|---|---|---|
| apriltag3 | 62.3% | 0.200 / 0.192 / 0.304 | 34.2 mm (0.55 %) | 4.12 / 25.64 deg | 0.14 |
| opencv-apriltag | 29.9% | 0.375 / 0.387 / 0.511 | 36.3 mm (0.86 %) | 0.67 / 19.10 deg | 0.26 |
| opencv-contour | 33.2% | 0.672 / 0.668 / 1.022 | 110.1 mm (2.37 %) | 1.59 / 26.96 deg | 0.02 |
| opencv-none | 33.2% | 0.586 / 0.599 / 0.848 | 67.1 mm (1.52 %) | 2.56 / 31.20 deg | 0.02 |
| opencv-subpix | 33.2% | 0.357 / 0.344 / 0.579 | 51.3 mm (1.01 %) | 2.12 / 30.43 deg | 0.02 |

Same forward tags for every detector (only tag views all detectors found):

| detector | corner err. median (px) | position err. median | rotation err. median / p95 |
|---|---|---|---|
| apriltag3 | 0.185 | 7.8 mm (0.20 %) | 0.80 / 26.47 deg |
| opencv-apriltag | 0.389 | 32.0 mm (0.83 %) | 0.51 / 14.79 deg |
| opencv-contour | 0.693 | 80.9 mm (2.18 %) | 0.91 / 23.71 deg |
| opencv-none | 0.610 | 48.1 mm (1.33 %) | 2.06 / 30.97 deg |
| opencv-subpix | 0.283 | 28.0 mm (0.77 %) | 1.07 / 29.71 deg |


| forward: detection rate and corner error vs tag size in the image |
|---|
| <img src="outputs/apriltag/forward_vs_size.png" width="820"> |

| circle: vs viewing angle |
|---|
| <img src="outputs/apriltag/circle_vs_angle.png" width="820"> |

| One tag at 50 deg, 8x zoom: true corners (green), detected (red) |
|---|
| <img src="outputs/apriltag/example_corners.png" width="820"> |

**Findings**

1. **Corner refinement matters more than the detector.** With the same
   OpenCV detections, the corner error is 0.61 px without refinement and
   0.25 px with `CORNER_REFINE_SUBPIX` (the setting `ar_guide.py` uses), and
   the median rotation error halves. `CONTOUR` refinement is *worse* than
   none on these sharp-edged tags.
2. **AprilTag 3 is the most accurate and sees farthest.** 0.15 px corner
   error, 2.7 mm position error at 3 m (0.09%), and it still finds tags of
   13 px side, where OpenCV needs about 25 px. It is 5x slower (0.15 s vs
   0.03 s per 5 MP frame, one core).
3. **Bias beats noise for distance.** SUBPIX has a small corner error but
   pulls the corners slightly *inwards* (mean -0.2 px along the diagonal), so
   the tag looks smaller and farther away: 16 mm position error at 3 m vs
   2.7 mm for AprilTag 3, although the corner errors differ by only 0.1 px.
4. **Conventions.** OpenCV's ArUco corners are 0.5 px up-left of AprilTag's
   convention and of the ground truth (pixel centres at integer coordinates);
   the measured mean offset was (-0.495, -0.49) px. The tables correct for it
   (`--no-shift` turns that off), except for OpenCV's AprilTag refinement,
   which already uses the centre convention. In your own pipeline, use the
   same convention for the corners and the principal point, or every pose
   carries a 0.5 px bias.
5. **Small or edge-on tags give unstable rotation.** In "forward" the 95th
   percentile rotation error is 15 to 31 deg for every detector: a 10 px tag
   does not constrain its own orientation. For AR this means: make markers
   large enough to cover at least about 30 px at the farthest viewing
   distance, and smooth the pose over frames.

```bash
pip install -r requirements.txt
python get_data.py                               # forward + circle (1.1 GB download)
python apriltag_eval.py -o outputs/apriltag      # about 20 min on one core
python apriltag_eval.py --report-only            # re-make tables / figures from per_tag.csv.gz
```

## AR guide (`ar_guide.py`, synthetic test)

### Pipeline (`ar_guide.py`)
1. One-time **camera calibration** (chessboard, see `cvcommon/calib.py`), or a
   65° field-of-view guess.
2. **ArUco detection** (4x4_50 dictionary, sub-pixel corners).
3. **solvePnP** with `SOLVEPNP_IPPE_SQUARE` → 6-DoF pose per marker
   (reprojection error reported).
4. A virtual card floating above the marker is **projected** with the pose
   and the rendered card is warped into the frame, with a "string" to the marker.
5. Stretch goal: **multiple markers** each trigger their own content from a
   JSON file; cards are drawn far to near.

### Run
```bash
python ar_guide.py markers --ids 0 1 2 --mm 80 -o printable/     # print at 100 %
python ar_guide.py run walk.mp4 --content content.json --marker-mm 80 --camera camera.json -o outputs/ar.mp4
python ar_guide.py run photo.jpg --marker-mm 80
python demo.py
```
`content.json`: `{"0": {"title": "Main Library", "body": ["Opened 1996", "..."], "color": [180, 90, 20]}}`

### Results (synthetic data)

45-frame camera sweep past 3 markers on a brick wall about 1.1 m away:
mean translation error 6 mm (max 16 mm).

| AR overlay on a marker |
|---|
| <img src="outputs/ar_frame.jpg" width="420"> |

Console output of `python demo.py`:

```text
135 marker poses, translation error mean 6.0 mm, max 16.4 mm (camera ~1.1 m away)
```

Files in [`outputs/`](outputs/): [`demo_log.txt`](outputs/demo_log.txt), [`ar_demo.mp4`](outputs/ar_demo.mp4). Re-running `python demo.py` regenerates all of them.

### Your data
Print markers (measure the printed black square), place them next to exhibits
or on building facades, record walking videos. Report pose jitter (std of
the pose of a static marker), the maximum working distance and angle, and the
effect of calibration vs the FOV guess. Next steps: pose smoothing (a
Kalman filter) and occlusion handling.
