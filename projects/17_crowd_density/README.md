# 17 · Hajj/Umrah Crowd Density Estimator

Estimates crowd density from an elevated camera, overlays a heat map with a
safe / caution / overcrowded level, and watches the rate of increase over time.

## Results on ShanghaiTech and the Mall video

**Data** (`get_data.py`):

* **ShanghaiTech** (Zhang et al., CVPR 2016), with every head annotated by
  a point. **Part B**: 716 street photos from elevated cameras, 9 to 578
  people (the Hajj/Umrah-like setting), split 400 train / 316 test. **Part A**:
  482 very dense internet photos, up to 3,139 people, split 300 / 182.
* **Mall** (Chen et al., BMVC 2012): 2,000 consecutive frames of one fixed
  surveillance camera, 13 to 53 people. It is **never used for training**:
  a new camera in a new place, as a deployment would be. Every 2nd frame is
  scored (1,000 frames).

**Methods.** All three counters are fitted on the training images and scored
once on the official test images:

* `texture`: ridge regression on per-cell texture features (classical
  baseline);
* `LoG blobs`: scale-normalised LoG head detector, with head size and
  threshold tuned on the training images;
* `CNN`: a density network on an ImageNet ResNet-18 (layers 1 to 3, a 2x
  upsampling and a dilated decoder, stride 8), trained on Part B for 25
  epochs. Its lighter weight makes CPU training possible: about 30 min
  (`train_cnn.py --arch resnet18`). The model with the best MAE on 10%
  held-out training images is kept (epoch 24).

| test set | texture MAE / RMSE | LoG blobs MAE / RMSE | **CNN** MAE / RMSE | mean true count |
|---|---|---|---|---|
| ShanghaiTech part B (316) | 53.5 / 75.3 | 63.0 / 92.9 | **14.1 / 30.2** | 124 |
| ShanghaiTech part A (182), CNN trained on B | 248.6 / 350.2 | 233.0 / 354.3 | 198.7 / 352.0 | 433 |
| Mall (1,000 frames, new camera, no training) | - | - | **6.3 / 7.3** | 31 |

| Part B test photos and predicted density | Predicted vs true count |
|---|---|
| <img src="outputs/eval/examples_part_B.jpg" width="520"> | <img src="outputs/eval/scatter_part_B.png" width="300"> |

**Rate-of-increase alarm on the Mall video** (the stretch goal). The count is
turned into a rate in people per minute (least-squares slope over a sliding
window), and the alarm sounds above +8 people per minute. The same alarm is
computed from the predicted counts and from the true counts:

| | value |
|---|---|
| correlation of the predicted rate with the true rate | **0.92** |
| frames where the two alarms agree | 88.9% |
| true alarm frames caught | 76% |
| predicted alarm frames that are true | 65% |

<img src="outputs/eval/mall_counts.png" width="700">

**Findings**

* **The CNN is 4 times more accurate than the classical counters on Part B**
  (MAE 14 vs 54 and 63). Texture regression only learns "busy image means
  many people", and the head detector confuses bags, shadows and patterned
  floors with heads. It also misses heads that touch.
* **A model trained on one crowd density does not transfer to a denser
  one.** On Part A (on average 433 people, often thousands), the Part B model
  undercounts heavily: the MAE of 199 is not much better than the
  baselines. Very dense crowds have heads a few pixels wide, which never
  appear in Part B. A deployment over the Hajj crowds must be trained on
  footage of that density (Part A, or JHU-Crowd / UCF-QNRF). Published
  CSRNet results are MAE 10.6 on B and 68 on A, each trained on its own part
  with a GPU.
* **Counts transfer to a new camera with a bias; rates transfer well.** On the
  Mall video the network undercounts most frames by a few people (it never
  saw this camera's angle or its people's size), but the offset changes
  slowly.
  So the rate of increase, which ignores a constant offset, follows the true
  rate closely (correlation 0.92). That is the reason the alarm is built on
  the rate: it works before any calibration on the new site. A few dozen
  annotated frames from the target camera would remove the bias.
* Part B photos are taken in daylight from about one storey up. Night
  footage, rain and much higher cameras need their own training images.

The trained model (fp16) is [`outputs/resnet18_B/model.pt`](outputs/resnet18_B/model.pt).

```bash
pip install -r requirements.txt
python get_data.py                                                   # ShanghaiTech A+B and Mall -> data/
python train_cnn.py --shanghaitech data/ShanghaiTech --part part_B --arch resnet18 --max-side 1024 --epochs 25 -o runs/resnet18_B
python evaluate.py --model runs/resnet18_B/model.pt -o outputs/eval
```

## Zone alarm: where is it dangerously packed? (`zone_alarm.py`)

A total count says how many people are in view, not where they are squeezed
together, and crowd crushes start in one spot: a gate, a stair, a corner. So
the scene is cut into a 4x4 grid of zones, and the density map gives each zone
a level of **safe**, **caution** or **DANGER**.

* **ShanghaiTech B** (316 test photos, 5,056 zones). The thresholds come from
  the *training* photos' true zone counts: caution above the 80th percentile
  (9 people per zone) and DANGER above the 95th (39 people). The comparison is
  an image-level alarm, which takes the photo's total count against the same
  percentiles of training totals and gives every zone that level.
* **Mall video** (new camera, never trained on; 12 zones inside the region of
  interest, 500 test frames). Density is measured per unit of **floor area**,
  using the dataset's perspective map, because far-away people look small but
  take up the same floor. The thresholds are set on the first half of the
  video and tested on the second half. Two variants are scored. "Raw" uses the
  true-density thresholds as they are. "Site-calibrated" uses thresholds on
  the predicted density, picked so the alarm fires as often as the true one
  did during the first half.

| test | zones | true DANGER | predicted DANGER | danger recall | danger precision | DANGER zones called safe | level accuracy (3 levels) |
|---|---|---|---|---|---|---|---|
| ShanghaiTech B, zone alarm | 5056 | 245 | 245 | 90% | 90% | 0 | 96% |
| ShanghaiTech B, image-level alarm | 5056 | 245 | 144 | 13% | 22% | 66 | 68% |
| Mall, raw thresholds | 6000 | 337 | 502 | 68% | 46% | 4 | 85% |
| Mall, site-calibrated | 6000 | 337 | 375 | 55% | 50% | 8 | 87% |

Test photos with the predicted level of each zone (yellow caution, red
DANGER). Each zone shows its predicted/true count, and a red frame marks a zone
that is truly DANGER:

<img src="outputs/zones/zones_shanghaitech.jpg" width="820">

| Mall: a test frame (predicted/true density per zone) | Mall: the busiest zone over time |
|---|---|
| <img src="outputs/zones/mall_zones_frame.jpg" width="400"> | <img src="outputs/zones/mall_zone_timeline.png" width="440"> |

**Findings**

* **The zone alarm finds where people are packed.** On ShanghaiTech B it
  catches 90% of the DANGER zones at 90% precision, and it **never calls a
  DANGER zone safe**. The image-level alarm, which only knows how crowded the
  whole photo is, catches 13%. Dense spots often sit in photos with a
  moderate total, typically the far part of a street seen from above.
* **On a new camera the zone alarm is weaker but still useful.** In the Mall
  video, predicted and true zone densities correlate at 0.85. The raw alarm
  catches 68% of DANGER zone-frames, at 46% precision, and calls only 4 of 337
  safe. Its misses are mostly one level low (caution), not safe. Calibrating
  the thresholds on the site trades recall for precision (55% / 50%), so the
  raw thresholds are the safer setting for this use. Fine-tuning on a few
  annotated frames from the camera would do more than moving thresholds.
* The percentile thresholds stand in for real limits. A deployment would set
  them in people per square metre (about 4 to 5 per m² is a common danger
  limit), which needs the camera calibrated to the ground (`monitor.py
  --area-m2` or a homography).

```bash
python zone_alarm.py --model outputs/resnet18_B/model.pt -o outputs/zones
```

## Synthetic crowd (pipeline check)

### Pipeline
* `density.py`, three counters of increasing power:
  1. **classical baseline**: per-cell edge density, gradient, texture and
     blob-response features → polynomial ridge regression (Week 4/14);
  2. **head-blob counting**: scale-normalised Laplacian-of-Gaussian maxima at
     the expected head size (good for sparse crowds, merges in dense ones);
  3. **CNN density regression**: CSRNet-style (VGG-16 front end + dilated
     back end, stride 8) trained on Gaussian density maps
     (`train_cnn.py`, ShanghaiTech loader included).
* `monitor.py`: density → **people per m²** per cell (visible area from
  `--area-m2`, or a ground homography that accounts for perspective) →
  colour-coded heat map; levels < 2 safe, 2-4 caution, > 4 overcrowded
  (edit `LEVELS` to the authority's guidance).
* Stretch goal: on video, the **rate of increase** (people per minute,
  least-squares slope over a sliding window) raises a `RAPID INCREASE`
  alarm before the density limit is hit; `timeline.csv` logs everything.

### Run
```bash
python train_cnn.py --shanghaitech data/ShanghaiTech --part part_B -o runs/csrnet --epochs 100
python monitor.py crowd.jpg --method cnn --model runs/csrnet/csrnet.pt --area-m2 400 -o outputs/
python monitor.py crowd.mp4 --method blob --head-px 12 --area-m2 400 --alarm-rate 120 -o outputs/
python demo.py           # add --cnn to also train CSRNet-lite (~6 min on CPU)
```

### Results (synthetic data: a pipeline check, not a benchmark)

6 test images, 77-312 people: texture regression MAE 5.0, LoG blobs MAE
30 (it undercounts the dense hotspot, as expected), CSRNet-lite trained 15
epochs from scratch on CPU MAE 8.1. On the filling-crowd clip the rate alarm
fires 2.2 s after the surge starts, while the count is still under the
density limit.

| Density map, single image | Video monitor with rate alarm |
|---|---|
| <img src="outputs/density_overlay.jpg" width="420"> | <img src="outputs/monitor_frame.jpg" width="420"> |

Console output of `python demo.py`:

```text
count error on 6 test images (true counts [135, 312, 157, 280, 213, 77]):
  texture regression   MAE    5.0   RMSE    5.3
  LoG blobs            MAE   30.0   RMSE   36.4
single image: true 320, estimated 264, peak 3.8/m2 -> CAUTION
clip: count 39 -> 306 (true 39 -> 393); surge starts at 15.0 s, first rate alarm at 17.2 s
```

Files in [`outputs/`](outputs/): [`demo_log.txt`](outputs/demo_log.txt), [`monitor.mp4`](outputs/monitor.mp4), [`timeline.csv`](outputs/timeline.csv). Re-running `python demo.py` regenerates all of them.

### Your data
Train on ShanghaiTech Part B (sparser, street level) or Part A (dense);
pretrained VGG weights (`build_csrnet(pretrained=True)`) matter a lot.
Demo on elevated-viewpoint footage of a crowded area (a stadium entrance,
Friday prayers, a station). Report MAE / RMSE against hand counts and show the
rate-of-increase timeline.
