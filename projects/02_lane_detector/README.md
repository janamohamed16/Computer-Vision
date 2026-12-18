# 02 · Ring-Road Lane & Vehicle-Edge Detector

A classical lane detector that a regulator could audit line by line.

## Pipeline (`lanes.py`, class `LaneDetector`)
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

## Run
```bash
python demo.py                                          # synthetic day + night clips
python lanes.py day.mp4 night.mp4 -o outputs --report outputs/report.json
```
The JSON report gives, per clip, the share of frames with both lanes found,
departure frames and the offset statistics: that is the day/night robustness
table for the write-up.

## Results (synthetic data)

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

## Your data
Mount a phone on the dashboard (centred), record day and night clips on the
Ring Road or any marked road; public alternatives: search "lane detection
dataset" on Kaggle (TuSimple, CULane). Tune `LaneConfig.roi` to your
camera's horizon. Discuss failure modes: worn paint, merging lanes,
strong shadows, rain.
