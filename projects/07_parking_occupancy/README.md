# 07 · Smart Parking Occupancy Counter

Reports which marked bays are occupied, from one fixed camera.

## Pipeline (`parking.py`)
1. **Bay ROIs** defined once as polygons in `bays.json`; `parking.py grid`
   splits a row (4 corners) into N equal bays.
2. Per-bay features:
   * **edge density** (Canny pixels inside the eroded bay; cars are full of
     edges, empty asphalt is not), robust to slow lighting changes;
   * **MOG2 foreground fraction** with a very slow learning rate, primed with
     a photo of the empty car park.
3. Occupied if the feature exceeds its threshold (`--method edge|mog2|both`).
4. **Temporal smoothing**: a bay changes state only after looking different
   for `hold` consecutive frames, so people walking through don't flip it.
5. Stretch goal: `occupancy_log.csv` (state per bay over time) and
   `occupancy_rate.png` (occupied % over the day), plus an annotated video.

## Run
```bash
python parking.py grid --corners "100,200;900,200;900,350;100,350" --n 10 --prefix A -o bays.json
python parking.py grid --corners "..." --n 10 --prefix B --append bays.json -o bays.json
python parking.py run lot.mp4 --bays bays.json --method edge -o outputs/
python parking.py run lot.mp4 --bays bays.json --method mog2 --empty empty_lot.jpg -o outputs/
python demo.py
```

## Results (synthetic data)

16 bays, cars arriving and leaving, a pedestrian crossing, cloud-like
lighting drift: 97.4 % per-bay-frame accuracy for both methods (the
remaining errors are the deliberate `hold` lag after each change). MOG2
needs the empty-lot frame; without it, cars parked at the start are learned
as background (that failure is worth showing in the report).

| Annotated frame (MOG2) | Occupancy over time (MOG2) |
|---|---|
| <img src="outputs/mog2/frame.jpg" width="420"> | <img src="outputs/mog2/occupancy_rate.png" width="420"> |

| Occupancy over time (edge density) |
|---|
| <img src="outputs/edge/occupancy_rate.png" width="420"> |

Console output of `python demo.py`:

```text
edge: per-bay-frame accuracy 97.4%  mean occupancy 43% (truth 43%)
mog2: per-bay-frame accuracy 97.4%  mean occupancy 43% (truth 43%)
```

Files in [`outputs/`](outputs/): [`demo_log.txt`](outputs/demo_log.txt), [`mog2/annotated.mp4`](outputs/mog2/annotated.mp4), [`edge/annotated.mp4`](outputs/edge/annotated.mp4), [`mog2/occupancy_log.csv`](outputs/mog2/occupancy_log.csv), [`bays.json`](outputs/bays.json). Re-running `python demo.py` regenerates all of them.

## Your data
Record a fixed clip from a window overlooking a campus car park (a time-lapse
over a day is ideal), or use a public set such as PKLot / CNRPark. Tune
`--edge-thresh` on a few labelled frames and report per-bay accuracy, then
the occupancy-rate chart over the day.
