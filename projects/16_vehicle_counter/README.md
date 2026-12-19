# 16 · Cairo Junction Vehicle Counter & Classifier

Counts and classifies vehicles crossing a line at a junction from one fixed
camera, and estimates their speed.

## Results on UA-DETRAC

**Data.** UA-DETRAC (Wen et al., CVIU 2020): 100 videos from 24 road and
junction cameras in Beijing and Tianjin, 960x540 at 25 fps, in sunny, cloudy,
rainy and night conditions. Every vehicle is boxed in every frame and typed
as car, van, bus or others (trucks and the rest). `get_data.py` builds two
things from the original release:

* **vehicle crops** for the classifier, split by video: 52 training videos
  for training, 8 for validation, and the 40 test videos (other cameras) for
  testing;
* **8 test videos for counting**, 2 per weather (11,910 frames, 474 vehicles
  crossing the line).

The counting line is placed automatically from the first 12 s of our own
tracks: perpendicular to the main traffic direction, through the middle of
the moving vehicles, as an installer would draw it. The ground truth is
every annotated vehicle whose box bottom crosses that same line. A counted
crossing is correct if it matches a true one within 1 s and 80 px.

### 1. Vehicle-type classifier (`detrac_eval.py train`)

ResNet-18 (ImageNet) on 112 px crops, class-weighted loss, cars subsampled to
6,000. Training takes 3 min on a CPU.

| test crops (40 unseen videos) | n | precision | recall |
|---|---|---|---|
| car | 7,352 | 97% | 82% |
| van | 485 | 29% | 68% |
| bus | 805 | 64% | 87% |
| others | 123 | 18% | 52% |
| **all** | 8,765 | accuracy **81.2%** | balanced accuracy **72.2%** |

### 2. Counting: MOG2 blobs vs a pretrained detector

The brief's classical pipeline (MOG2, morphology, tracker, line) is compared
with the same tracker and line fed by a **COCO-pretrained Faster R-CNN
(MobileNet-V3 FPN, torchvision)**. Its car, bus and truck boxes are used,
with class-agnostic NMS, on every 2nd frame. The detector was not trained on
UA-DETRAC. Each counted track gets its type from the crop classifier
(majority vote over its largest crops).

| video | weather | true | MOG2: counted | MOG2: crossing P / R | detector: counted | detector: crossing P / R |
|---|---|---|---|---|---|---|
| MVI_39051 | sunny | 28 | 31 | 81% / 89% | 26 | 100% / 93% |
| MVI_39271 | sunny | 45 | 34 | 94% / 71% | 49 | 90% / 98% |
| MVI_40701 | cloudy | 59 | 53 | 77% / 69% | 55 | 91% / 85% |
| MVI_40854 | cloudy | 72 | 67 | 82% / 76% | 69 | 96% / 92% |
| MVI_40864 | rainy | 55 | 66 | 65% / 78% | 72 | 67% / 87% |
| MVI_40892 | rainy | 69 | 49 | 76% / 54% | 90 | 59% / 77% |
| MVI_40743 | night | 67 | 73 | 79% / 87% | 66 | 92% / 91% |
| MVI_40793 | night | 79 | 84 | 69% / 73% | 71 | 93% / 84% |
| **all** | | **474** | 457 (-4%) | 76% / 74% | 498 (+5%) | **83% / 87%** |

| | MOG2 | detector |
|---|---|---|
| boxes matching an annotated vehicle (IoU 0.5), precision / recall | 25-58% / 10-52% | **76-93% / 57-91%** |
| type accuracy of correctly counted vehicles | 70% | 71% |
| CPU time for the 8 videos | about 3 min | about 40 min (4 cores) |

MOG2 boxes (red) against the annotations (green), and the detector's boxes:

| MOG2, cloudy | Detector, rainy |
|---|---|
| <img src="outputs/detrac/frame_MVI_40701.jpg" width="420"> | <img src="outputs/detrac_coco/frame_MVI_40864.jpg" width="420"> |

**Findings**

* **The total count hides the errors.** MOG2 is only 4% off in total, but it
  finds just 74% of the real crossings. Missed vehicles and false counts
  cancel out. Crossing precision and recall are the honest measures.
* **MOG2 is the weak link.** Its boxes rarely match a real vehicle. Dark cars
  on dark asphalt break up into their lights and windows, queued cars merge
  into one blob, and in rain the wet road reflects and the background keeps
  changing. A pretrained detector, with no training on this dataset, raises
  crossing recall from 74% to 87% and precision from 76% to 83%. It is best
  at night (92% / 91%), where headlights fool background subtraction.
* **Rain is still hard for both.** With the detector, both rainy videos are
  overcounted by about 30%. Vehicles queue right on the line in heavy, slow
  traffic, and when a track breaks behind a bus, the vehicle is counted
  again with a new id. Fixes to try: a re-identification step that joins
  broken tracks (appearance plus position), or counting only tracks that
  pass a second line too.
* **Vehicle type is the weakest step (71%).** The classifier is trained with
  class weights, so it calls more than 1 car in 4 a van, a bus or "others". With 90% cars on the
  road, that turns into 79 "vans" counted for 25 real ones. Vans also look
  like cars from above. Better choices: tune the class priors on the
  validation videos, or move the threshold toward the real class mix. Bus
  and van need more training crops (334 bus crops in training).
* **The speed estimate needs a measured ground plane**, which UA-DETRAC does
  not provide, so speed is only tested on the synthetic junction below.

```bash
pip install -r requirements.txt
python get_data.py                                                # UA-DETRAC -> data/detrac
python detrac_eval.py train -o runs/detrac_cls                    # crop classifier
python detrac_eval.py count --model runs/detrac_cls/model.pt -o outputs/detrac                        # MOG2
python detrac_eval.py count --detector coco --stride 2 --model runs/detrac_cls/model.pt -o outputs/detrac_coco
```

The classifier (fp16) is [`outputs/detrac_cls/model.pt`](outputs/detrac_cls/model.pt);
per-video numbers are in `outputs/detrac*/counting.md` and `counting.json`.

## Synthetic junction (pipeline check)

### Pipeline (`counter.py`)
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

### Run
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

### Results (synthetic data)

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

### Your data
Record 10-20 min from a footbridge or building overlooking a junction
(fixed phone, landscape). Label a few hundred crops for the classifier.
Report count accuracy against a manual count, the confusion matrix of
classes, and speed error against a few vehicles timed between two markings.
Known failure modes to discuss: occlusion merges blobs in dense traffic,
stopped vehicles fade into the background.
