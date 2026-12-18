# 16 · Cairo Junction Vehicle Counter & Classifier

Counts and classifies vehicles crossing a line at a junction from one fixed
camera, and estimates their speed.

## Pipeline (`counter.py`)
1. **MOG2** background subtraction (shadows removed) + **morphological
   cleanup** (open, close, dilate) → blobs (Week 13).
2. **Tracking**: Hungarian assignment on predicted centroid distance.
3. **Line-crossing counter** with direction (A→B / B→A).
4. **Classification** per track: a transfer-learned CNN on the track's best
   crops with majority vote (Week 12), or a fallback rule on the vehicle's
   length on the ground.
5. Stretch goal: **speed** from the calibrated ground plane (homography from
   4 measured points to metres) and the displacement over the middle of the track.
6. Annotated video and `counts.json` (per class, per direction, speeds).

## Run
```bash
# 1) count with the size rule and save crops for labelling
python counter.py junction.mp4 --line "100,400;1180,400" --ground ground.json --save-crops crops/
# 2) fix labels by moving crops between crops/{bus,car,motorcycle,truck}/, then
python train_classifier.py crops/ -o runs/vehicles --epochs 8
# 3) count with the CNN
python counter.py junction.mp4 --line "100,400;1180,400" --model runs/vehicles/model.pt --ground ground.json
python demo.py
```
`ground.json`: `{"image": [[x,y] x4], "world_m": [[X,Y] x4]}`, e.g. the corners of
a lane-marking rectangle whose size you measured or know from road standards.

## Results (synthetic data)

13 vehicles of 4 classes in both directions: all counted and classified
correctly, directions correct, speeds mostly within 3 % (worst case 16 %, a
bus entering the view).

| Tracked, classified vehicles with speeds | Crop CNN confusion matrix |
|---|---|
| <img src="outputs/annotated_frame.jpg" width="420"> | <img src="outputs/cnn/confusion_matrix.png" width="420"> |

Console output of `python demo.py`:

```text
counted: {'motorcycle': 3, 'car': 6, 'bus': 2, 'truck': 2} | truth: {'motorcycle': 3, 'car': 6, 'bus': 2, 'truck': 2}
by direction: {'B->A': {'motorcycle': 2, 'bus': 2, 'car': 3}, 'A->B': {'car': 3, 'motorcycle': 1, 'truck': 2}}
  bus        est. km/h [39.3, 51.1]  true [46.9, 54.9]
  car        est. km/h [33.1, 39.7, 42.2, 44.2, 49.2, 49.5]  true [34.0, 40.8, 43.5, 45.1, 50.7, 50.9]
  motorcycle est. km/h [25.4, 45.1, 48.6]  true [25.8, 45.7, 49.5]
  truck      est. km/h [28.2, 43.9]  true [29.1, 45.6]
counted with CNN labels: {'motorcycle': 3, 'car': 6, 'bus': 2, 'truck': 2}
```

Files in [`outputs/`](outputs/): [`demo_log.txt`](outputs/demo_log.txt), [`annotated.mp4`](outputs/annotated.mp4), [`counts.json`](outputs/counts.json), [`cnn/model.pt`](outputs/cnn/model.pt). Re-running `python demo.py` regenerates all of them.

## Your data
Record 10-20 min from a footbridge or building overlooking a junction
(fixed phone, landscape). Label a few hundred crops for the classifier.
Report count accuracy against a manual count, the confusion matrix of
classes, and speed error against a few vehicles timed between two markings.
Known failure modes to discuss: occlusion merges blobs in dense traffic,
stopped vehicles fade into the background.
