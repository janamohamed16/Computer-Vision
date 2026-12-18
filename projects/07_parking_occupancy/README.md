# 07 · Smart Parking Occupancy Counter

Reports which marked bays are occupied, from one fixed camera. Evaluated on
**PKLot**, 12,416 real photos of three car parks (`pklot.py`); the
video pipeline with MOG2 (`parking.py`) is kept below.

## Results on PKLot (`pklot.py`)

**Data.** PKLot (de Almeida et al. 2015): fixed cameras over three car
parks in Curitiba, one photo every 5 minutes for 30 to 37 days each, sunny,
cloudy and rainy, every bay labelled. Split by **whole days**: first 60% of
days train, next 10% validation, last 30% test, so test photos come from days
the models never saw. A harder second test trains on two car parks and tests
on the third, a camera never seen in training.

**Methods.** Each bay polygon is warped flat to a 32x32 crop. Then:
`edge` (edge density vs a threshold, the classical baseline), `features`
(gradient-boosted trees on 9 hand-made features, including the difference to
a model of that bay when empty), `cnn` (a mAlexNet-style CNN, about 30k
weights, trained on up to 120k bay crops), and `cnn + smoothing` (median of
3 consecutive photos per bay).

#### Same car park, later days (accuracy per bay-photo on the test days)

| method | pucpr | ufpr04 | ufpr05 | state changes predicted / true |
|---|---|---|---|---|
| edge | 89.42% | 75.85% | 81.33% | 10645 / 4031 |
| features | 99.75% | 82.65% | 96.88% | 8118 / 4031 |
| cnn | 99.90% | 89.64% | 97.38% | 6488 / 4031 |
| cnn + smoothing | 99.83% | 90.22% | 96.96% | 4114 / 4031 |

#### Accuracy by weather (cnn + smoothing)

| lot | cloudy | rainy | sunny |
|---|---|---|---|
| pucpr | 99.85% | 99.73% | 99.86% |
| ufpr04 | 92.62% | 92.75% | 85.76% |
| ufpr05 | 99.54% | 98.48% | 96.33% |

#### New car park (trained on the other two, tested on this one)

| method | pucpr | ufpr04 | ufpr05 |
|---|---|---|---|
| edge | 90.24% | 75.32% | 83.62% |
| features | 88.33% | 78.22% | 91.02% |
| cnn | 96.70% | 80.82% | 89.44% |
| cnn + smoothing | 96.93% | 80.75% | 89.42% |

| ufpr04 test frame (green empty, red occupied, yellow wrong) | Occupancy over one test day |
|---|---|
| <img src="outputs/pklot/frame_ufpr04.jpg" width="420"> | <img src="outputs/pklot/occupancy_ufpr04.png" width="420"> |

| pucpr: occupancy over one test day |
|---|
| <img src="outputs/pklot/occupancy_pucpr.png" width="820"> |

**Findings**

* **The learned models are far better than the edge threshold** (pucpr
  99.9% vs 89.4%). Edge density fails on wet asphalt, lane markings and
  shadows, which all have edges.
* **The camera matters more than the model.** pucpr (10th floor, steep view,
  bays fully visible) reaches 99.8%; ufpr04 (4th floor) only about 90%: many
  bays are partly hidden behind trees and seen at a shallow angle, so a car
  in one bay covers its neighbour. ufpr04 is also worst in sun (85.8%),
  when tree shadows move across the bays.
* **Smoothing fixes flicker, not accuracy.** It barely changes accuracy but
  cuts the predicted state changes from 6,488 to 4,114 (true: 4,031), so an
  "a bay just became free" notification becomes trustworthy.
* **A new camera costs 3 to 9 points.** Trained on the other two lots, the
  CNN gets 96.7% on pucpr and 80.8% on ufpr04. In practice: label a day or
  two from each new camera.

The pucpr CNN is saved as `outputs/pklot/cnn_pucpr.pt` (fp16).

```bash
pip install -r requirements.txt
python get_data.py                                   # PKLot (Hugging Face Voxel51/PKLot) -> data/pklot
python pklot.py -o outputs/pklot --cnn-epochs 5      # about 15 min on 3 CPU cores
```

## Video pipeline (`parking.py`, synthetic test)

### Pipeline (`parking.py`)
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

### Run
```bash
python parking.py grid --corners "100,200;900,200;900,350;100,350" --n 10 --prefix A -o bays.json
python parking.py grid --corners "..." --n 10 --prefix B --append bays.json -o bays.json
python parking.py run lot.mp4 --bays bays.json --method edge -o outputs/
python parking.py run lot.mp4 --bays bays.json --method mog2 --empty empty_lot.jpg -o outputs/
python demo.py
```

### Results (synthetic data)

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

### Your data
Record a fixed clip from a window overlooking a campus car park (a time-lapse
over a day is ideal), or use a public set such as PKLot / CNRPark. Tune
`--edge-thresh` on a few labelled frames and report per-bay accuracy, then
the occupancy-rate chart over the day.
