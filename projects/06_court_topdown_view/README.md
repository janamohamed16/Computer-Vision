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

## In / out line calls from the court geometry (`line_calls.py`)

Once the court is registered, a bounce seen at image point *p* lands at court
point H⁻¹(*p*). Calling it in or out is then a comparison with the court lines
in metres, like an electronic line judge. **How close to a line can our
registration make that call?**

**Test.** The 400 broadcast frames have exact court keypoints but no
labelled bounces, so bounces are placed on the real frames' geometry:

* The true homography of each frame comes from its 14 annotated keypoints.
* Bounces are placed near the lines a singles point is judged on: the side
  lines and baselines, plus the service lines for serves. Each is at a known
  distance inside or outside the line: 1, 2, 5, 10, 20 or 50 cm, 432 bounces
  per frame.
* Each bounce is projected into the image with the true homography. That is
  where the camera really sees it. Optionally it is moved by 2 px of
  ball-detection noise, then mapped back to the court with the homography
  `tennis.py` found.
* The call is compared with the truth. A line counts as zero width here.

| frames | ball-position noise | call correct at 1 cm | call correct at 2 cm | call correct at 5 cm | call correct at 10 cm | call correct at 20 cm | call correct at 50 cm | court-position error at the lines (median) |
|---|---|---|---|---|---|---|---|---|
| all frames (400) | 0 px | 59% | 67% | 81% | 89% | 93% | 94% | 6.2 cm |
| all frames (400) | 2 px | 54% | 59% | 69% | 79% | 87% | 93% | 13.3 cm |
| well-registered frames (326) | 0 px | 60% | 69% | 85% | 95% | 99% | 100% | 5.2 cm |
| well-registered frames (326) | 2 px | 55% | 59% | 72% | 83% | 92% | 99% | 10.9 cm |

| | value |
|---|---|
| frames whose court is registered to within 10 cm at the lines | 72.5% |
| one image pixel along the court's depth, far baseline / near baseline | 12 cm / 3.4 cm |
| call correct at 10 cm, near half / far half (well-registered frames, no noise) | 97% / 94% |
| the same with 2 px ball noise | 89% / 76% |

Bounces 5 and 20 cm from the lines in a typical frame (25th-percentile
registration error, 4 cm). The dot colour is our call (green in, red out), and
yellow rings mark the wrong calls:

<img src="outputs/line_calls/line_calls_example.jpg" width="760">

<img src="outputs/line_calls/position_error_hist.png" width="460">

**Findings**

* **Clear calls are reliable on a well-registered frame.** A ball 20 cm or
  more from the line is called right 99 to 100% of the time, and 95% at
  10 cm. That is enough for an amateur match, a coaching app or a "was that
  close?" replay.
* **Close calls are not, and the camera is the reason.** One broadcast
  pixel at the far baseline covers about 12 cm of court depth. A ball 1 to
  5 cm from the line is called little better than a coin toss (55 to 85%),
  even with a perfect court fit. Professional systems (Hawk-Eye, about 3 mm)
  use about 10 high-speed cameras placed for the purpose, and triangulate the
  ball in 3D.
* **Ball detection matters as much as the court.** 2 px of ball-position
  error, which is realistic for a blurred ball, doubles the position error
  (5 cm to 11 cm). Far-half calls at 10 cm drop from 94% to 76%.
* **Registration failures turn into wrong calls.** On the 18.5% of frames
  registered worse than 50 cm, about a third of even the 50 cm calls are wrong. A line-calling system
  must check the fit first (for example the paint coverage score from
  `tennis.py`) and refuse to call on a bad frame.
* Not covered: finding the bounce frame and the ball centre, which needs a
  ball tracker such as TrackNet.

```bash
python line_calls.py -o outputs/line_calls     # registers the 400 frames (~10 min) and scores the calls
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
