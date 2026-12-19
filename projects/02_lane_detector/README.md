# 02 · Ring-Road Lane & Vehicle-Edge Detector

A classical lane detector that a regulator could audit line by line
(`lanes.py`), evaluated on **real highway dashcam video, the TuSimple
benchmark** (`tusimple.py`).

## Results on TuSimple (`tusimple.py`)

**Data.** TuSimple lane benchmark (2017): US highway dashcam clips,
1280x720, 20 frames per clip, every lane marking of the last frame
labelled. The public Hugging Face copy holds all labels but only some of the
clips' images: **233 test clips** and 267 training clips with all 20 frames.
The detector's settings were tuned by grid search (ROI, Canny, Hough, slope
limit; 54 combinations) on the **training** clips and then frozen.

**Measures.** The **ego lane** is what a departure warning needs: for the
two labelled lines nearest the car, the share of their labelled points we
hit within 20 px (*point accuracy*), and the share of those lines found with
at least 85% of points (the official rule). We also give the official
TuSimple numbers, which count *every* lane on the road; our detector only
looks for the ego lane, so its official false-negative rate is high by design.
The lane-departure check compares the car's offset from the lane centre
computed from our lines and from the labelled lines (3.7 m lanes, "warn"
above 25% of half a lane).

| setting | ego-lane point accuracy | ego lines found | official accuracy | official FP | official FN | offset error (median) | departure warning agrees |
|---|---|---|---|---|---|---|---|
| default | 14.8% | 0.0% | 8.0% | 99.1% | 100.0% | 0.13 m | 81.4% |
| tuned | 35.6% | 0.0% | 19.5% | 98.3% | 100.0% | 0.09 m | 91.3% |
| tuned + video | 38.7% | 0.0% | 21.3% | 100.0% | 100.0% | 0.09 m | 87.7% |
| tuned + video + extended to horizon | 54.8% | 34.7% | 30.6% | 65.5% | 81.6% | 0.09 m | 87.7% |

Test clips with the labelled points (green dots), our left (blue) and right
(red) lines, and the ROI (yellow):

<img src="outputs/tusimple/examples.jpg" width="820">

**Findings**

* **Tuning on real data matters most**: the hand-set parameters reach 15%
  point accuracy, the tuned ones 36%. Real highways have much stronger edges
  (tyre marks, concrete joints, barriers) than the synthetic clips, so the
  tuned Canny thresholds are higher (80/200) and the Hough threshold stricter.
* **Extending the lines to the vanishing point** (where the left and right
  fits meet) raises point accuracy from 39% to 55% and the share of lines
  found from 0% to 35%. The ROI only looks at the near road, but the labels
  go almost up to the horizon; on a straight road the near-field line is
  also right far away.
* **Video smoothing** (EMA over the 20 frames) helps the lines appear
  (both lines output on 84% of clips vs 65%) but barely changes accuracy.
* **The departure decision is right 88 to 91% of the time** with a median
  offset error of 9 cm, even when the line points are off: the offset only
  needs the lines near the car.
* **Where it fails** (see the examples): the left fit locks onto the road
  edge, a concrete barrier or the shoulder line instead of the lane line,
  and curves, which a straight `x = a*y + b` fit cannot follow. Accuracy is
  lower on the 0531 clips (41%) than on 0601 (74%). Fixes: a second-order
  fit (or a sliding-window search in a bird's-eye view), and choosing the
  candidate line closest to the expected lane width instead of the
  strongest one. Learned detectors reach above 95% on the full TuSimple
  test set; this one needs no training data, runs in milliseconds and every
  step can be inspected.

```bash
pip install -r requirements.txt
python get_data.py                                  # TuSimple (Hugging Face copy) -> data/tusimple
python tusimple.py -o outputs/tusimple              # grid search on train clips + test (~25 min, 3 cores)
python tusimple.py -o outputs/tusimple --reuse-tuned  # skip the grid search
```

## Synthetic clips (`lanes.py`, day and night)

### Pipeline (`lanes.py`, class `LaneDetector`)
1. Grayscale (+ yellow-paint boost, CLAHE) and Gaussian blur.
2. Canny edges, masked by a **trapezoidal ROI**.
3. `HoughLinesP` segments.
4. **Slope-based split**: negative slope = left lane, positive = right;
   near-horizontal segments (car edges, shadows) are rejected.
5. Length-weighted line fit `x = a·y + b` per side.
6. **Temporal smoothing**: exponential moving average; a lane is kept for
   up to 10 frames when it disappears (dashed lines, occlusion).
7. **Lane-departure warning** (stretch goal): lateral offset of the camera from
   the lane centre in metres (lane width 3.5 m), warning above 25 % of half a lane.

Every stage is a separate method, so a report can show edges, ROI, raw
segments and fitted lanes side by side.

### Run
```bash
python demo.py                                          # synthetic day + night clips
python lanes.py day.mp4 night.mp4 -o outputs --report outputs/report.json
```
The JSON report gives, per clip, the share of frames with both lanes found,
departure frames and the offset statistics: that is the day/night robustness
table for the write-up.

### Results (synthetic data)

Day: both lanes in 100 % of frames, mean offset error 0.12 m.
Night (dark, noisy, headlights): 99 %, 0.12 m.

| Day | Night, with departure warning |
|---|---|
| <img src="outputs/day_frame.jpg" width="420"> | <img src="outputs/night_frame.jpg" width="420"> |

Console output of `python demo.py`:

```text
day: both lanes 100% of frames, mean offset error 0.12 m, departure frames 60
night: both lanes 99% of frames, mean offset error 0.12 m, departure frames 59
```

Files in [`outputs/`](outputs/): [`demo_log.txt`](outputs/demo_log.txt), [`synthetic_day_lanes.mp4`](outputs/synthetic_day_lanes.mp4), [`synthetic_night_lanes.mp4`](outputs/synthetic_night_lanes.mp4), [`robustness_report.json`](outputs/robustness_report.json). Re-running `python demo.py` regenerates all of them.

### Your data
Mount a phone on the dashboard (centred), record day and night clips on the
Ring Road or any marked road; public alternatives: search "lane detection
dataset" on Kaggle (TuSimple, CULane). Tune `LaneConfig.roi` to your
camera's horizon. Discuss failure modes: worn paint, merging lanes,
strong shadows, rain.
