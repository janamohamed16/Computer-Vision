# 17 · Hajj/Umrah Crowd Density Estimator

Estimates crowd density from an elevated camera, overlays a heat map with a
safe / caution / overcrowded level, and watches the rate of increase over time.

## Pipeline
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

## Run
```bash
python train_cnn.py --shanghaitech data/ShanghaiTech --part part_B -o runs/csrnet --epochs 100
python monitor.py crowd.jpg --method cnn --model runs/csrnet/csrnet.pt --area-m2 400 -o outputs/
python monitor.py crowd.mp4 --method blob --head-px 12 --area-m2 400 --alarm-rate 120 -o outputs/
python demo.py           # add --cnn to also train CSRNet-lite (~6 min on CPU)
```

## Results (synthetic data: a pipeline check, not a benchmark)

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

## Your data
Train on ShanghaiTech Part B (sparser, street level) or Part A (dense);
pretrained VGG weights (`build_csrnet(pretrained=True)`) matter a lot.
Demo on elevated-viewpoint footage of a crowded area (a stadium entrance,
Friday prayers, a station). Report MAE / RMSE against hand counts and show the
rate-of-increase timeline.
