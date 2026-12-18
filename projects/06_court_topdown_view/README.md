# 06 · Sports Court Line Detector & Top-Down Tactical View

Registers a sports court in a broadcast frame: finds the court lines, fits
the homography between the image and the real court (ITF / FIBA / futsal
dimensions) and warps the frame into a top-down tactical view.

The main evaluation is on **real TV broadcast frames of tennis** (hard, clay
and grass courts) with hand-labelled court keypoints. The older basketball /
futsal pipeline (`court.py`) is kept further down.

## Results on real broadcast frames (`tennis.py`)

**Data.** TennisCourtDetector dataset (8,841 labelled 1280x720 frames from
ATP broadcasts, 14 court keypoints per frame). `get_data.py` draws 400 frames
at random from the official *validation* split as the test set and 120 frames
from the *training* split for tuning. All thresholds were tuned on the 120
training frames only; the 400 test frames were run once.

| measure (400 test frames) | value |
|---|---|
| court found | 100% |
| median keypoint error | **2.1 px** |
| frames with median keypoint error <= 5 px | **80.2%** |
| frames with median keypoint error <= 10 px | 81.5% |
| frames with all 14 keypoints within 5 px | 48.5% |
| gross failures (median error > 50 px) | 14.8% |
| time per 1280x720 frame (CPU, one core) | 1.2 s |

Per-keypoint median error is 1.5 to 3.7 px; the near-baseline corners are
the worst (3.3 to 3.7 px) because they are the farthest from the other lines
and closest to the camera, where 1 cm of court is the most pixels.

The errors are **bimodal** (see the histogram): a frame is either registered
to within a few pixels or the template is matched to the wrong set of lines.
There is almost nothing in between, so the 81.5% "within 10 px" is
effectively the success rate.

<img src="outputs/tennis/error_hist.png" width="520">

| Clay (Monte Carlo): fitted court (red), labelled keypoints (green), top-down view |
|---|
| <img src="outputs/tennis/example_0_clay.jpg" width="820"> |

| Hard court (Shanghai) |
|---|
| <img src="outputs/tennis/example_1_hard.jpg" width="820"> |

| Grass (Eastbourne) |
|---|
| <img src="outputs/tennis/example_2_grass.jpg" width="820"> |

**Failures.** The worst test frames, with the line mask on the right:

<img src="outputs/tennis/failure_0.jpg" width="820">
<img src="outputs/tennis/failure_1.jpg" width="820">

The line mask is clean in both, so detection is not the problem; the
*assignment* is. The court has repeated parallel lines (doubles and singles
side lines 1.37 m apart, service line and baseline), and a hypothesis that
is shifted by one line pair still lands most of its length on white paint.
When the far baseline is short and thin (far from the camera) the shifted
hypothesis can score higher. Fixes that would help: temporal tracking (the
court does not move between frames of one shot, so a jump is a failure),
or a learned keypoint detector trained on the thousands of labelled frames
in the dataset (this method uses no training at all, only 120 frames to
pick thresholds).

### Method
1. **Line mask**: low-saturation pixels at least 15 levels brighter than the
   21x21 local mean, minus blobs wider than 7 px (players, logos), minus
   dense white texture (the net mesh), restricted to the playing surface
   (the largest region of uniform court colour).
2. **Hough lines** with non-maximum suppression, split into "across" lines
   (baselines, service lines) and "along" lines (side lines, centre line).
3. **Template matching**: each pair of across-lines x each pair of
   along-lines is assigned to each possible pair of real court lines, giving
   4 intersections and a homography. Each hypothesis is checked (the court
   must be convex and in front of the camera) and scored by how much of the
   projected court lands on paint, weighted by projected length.
4. **Refinement**: each court line is re-fitted to the paint pixels near its
   projection and the homography is re-estimated from all 14 intersections
   (kept only if it improves the score).
5. **Top-down view**: the frame is warped onto the court diagram.

### Run
```bash
pip install -r requirements.txt
python get_data.py                         # ~600 MB of the 7 GB zip, read by HTTP range requests
python tennis.py eval -o outputs/tennis    # the table and figures above
python tennis.py frame.png -o out/         # one frame -> overlay.jpg, topdown.jpg, keypoints
```

## Basketball / futsal photos (`court.py`, synthetic test)

Finds a basketball or futsal court in a photo from the stands and warps it
into a top-down tactical diagram.

### Pipeline (`court.py`)
1. **Line segmentation**: bright, low-saturation pixels clearly brighter
   than the local floor; tiny specks removed.
2. **HoughLinesP** segments, clustered into the two court directions.
3. The outermost line of each direction = court boundary (refitted from
   all collinear segments); intersections = 4 corners.
4. **Template matching**: the corners are assigned to the FIBA (28 x 15 m) or
   futsal (40 x 20 m) template so the long image side maps to the court length.
5. **Homography** → warp to the diagram; the template is back-projected onto
   the photo to show the fit.
6. Stretch goal: **project player / ball pixels** (`--points`) onto the court in metres.

### Run
```bash
python demo.py
python court.py frame.jpg --sport basketball --points "412,530;700,610" -o outputs/
python court.py frame.jpg --corners "x,y;x,y;x,y;x,y"     # manual corners if detection fails
```

### Results (synthetic data)

Broadcast-style views with players and a crowd: corner error ≤ 3.4 px,
projected player positions within 0.04 m (basketball) and 0.16 m (futsal).

| Basketball: fitted court lines | Basketball: top-down view |
|---|---|
| <img src="outputs/basketball_fit.jpg" width="420"> | <img src="outputs/basketball_topdown.jpg" width="420"> |

| Futsal: fitted court lines | Futsal: players on the tactical diagram |
|---|---|
| <img src="outputs/futsal_fit.jpg" width="420"> | <img src="outputs/futsal_diagram.png" width="420"> |

Console output of `python demo.py`:

```text
basketball: max corner error 0.9px, player position error mean 0.02 m / max 0.03 m
futsal: max corner error 3.4px, player position error mean 0.14 m / max 0.16 m
```

Files in [`outputs/`](outputs/): [`demo_log.txt`](outputs/demo_log.txt). Re-running `python demo.py` regenerates all of them.

### Your data
Photograph the campus court from the stands or a fixed camera, ideally with
all four corners visible. If a corner is hidden, the next step is matching
inner lines (centre line, key) to the template; `draw_detection` makes
misfits easy to see. Use the player projection to plot positions over a
few frames of a match.
