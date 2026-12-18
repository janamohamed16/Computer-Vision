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

## Synthetic results
13 vehicles of 4 classes in both directions: all counted and classified
correctly, directions correct, speeds mostly within 3 % (worst case 16 %, a
bus entering the view).

## Your data
Record 10-20 min from a footbridge or building overlooking a junction
(fixed phone, landscape). Label a few hundred crops for the classifier.
Report count accuracy against a manual count, the confusion matrix of
classes, and speed error against a few vehicles timed between two markings.
Known failure modes to discuss: occlusion merges blobs in dense traffic,
stopped vehicles fade into the background.
