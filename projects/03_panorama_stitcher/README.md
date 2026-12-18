# 03 · Landmark & Campus Panorama Stitcher

From-scratch N-image stitching (it does **not** call `cv2.Stitcher`), with
automatic image ordering and multi-band blending (`stitch.py`). Its
alignment is evaluated on the **UDIS-D benchmark, 1,106 real photo pairs**
(`udis_eval.py`).

## Results on UDIS-D (`udis_eval.py`)

**Data.** UDIS-D test set (Nie et al., *Unsupervised Deep Image Stitching*,
IEEE TIP 2021): 1,106 pairs of 512x512 frames from hand-held video of campus
scenes, streets, indoor corridors, at night and in snow, with parallax,
little texture and exposure changes.

**Measure.** Real scenes have no single true homography (they are not
flat), so, as in the UDIS papers, image 1 is warped onto image 0 and the two
are compared where they overlap: PSNR and SSIM in the overlap. Pairs are
split into easy / moderate / hard thirds by how different the two frames are
before alignment (PSNR of the unaligned pair). A method that finds no usable
homography falls back to no alignment and is counted in "no homography found".

UDIS-D test set, 1106 real pairs. PSNR (dB) / SSIM in the overlap after warping image 1 onto image 0.

| method | easy | moderate | hard | all | no homography found | s / pair |
|---|---|---|---|---|---|---|
| identity | 15.62 / 0.432 | 12.54 / 0.281 | 10.44 / 0.310 | 12.86 / 0.341 | 0 | 0.00 |
| orb | 23.92 / 0.749 | 21.43 / 0.663 | 20.07 / 0.680 | 21.81 / 0.698 | 28 | 0.06 |
| sift | 24.33 / 0.776 | 22.02 / 0.712 | 20.76 / 0.715 | 22.37 / 0.734 | 31 | 0.20 |
| sift-magsac | 24.41 / 0.777 | 22.13 / 0.713 | 20.73 / 0.714 | 22.43 / 0.734 | 34 | 0.20 |
| sift+ecc | 24.82 / 0.777 | 22.49 / 0.703 | 21.80 / 0.722 | 23.04 / 0.734 | 31 | 0.23 |

ECC refinement improved 625 of 1106 pairs by more than 0.05 dB.

| Snowy lake | Campus |
|---|---|
| <img src="outputs/udis/pano_00002.jpg" width="420"> | <img src="outputs/udis/pano_00100.jpg" width="420"> |

| Through a window (reflections) | Car park (parallax: the near cars ghost slightly) |
|---|---|
| <img src="outputs/udis/pano_00500.jpg" width="420"> | <img src="outputs/udis/pano_01000.jpg" width="420"> |

Left: the two inputs; right: the multi-band blended result (SIFT + ECC homography).

**Findings**

* **Features + RANSAC do most of the work**: from 12.9 dB unaligned to
  22.4 dB with SIFT. SIFT beats ORB by 0.6 dB; both give up on about 30 pairs
  (ORB 28, SIFT 31).
* **MAGSAC++ adds almost nothing** here (+0.06 dB): with 4,000 SIFT
  features and the ratio test, plain RANSAC already finds the right model;
  the error left is not from outliers.
* **Dense refinement (ECC) helps most, and most on hard pairs** (+0.7 dB
  overall, +1.0 dB on the hard third; better on 625 of 1,106 pairs). Feature
  matches cluster on textured areas; ECC uses every pixel of the overlap.
* **What is left is parallax.** One homography is only exact for a flat
  scene or a camera that only rotates. With near and far objects (the car
  park) no homography aligns both; mesh-based warps (APAP) or learned
  warps (UDIS, UDIS++) bend the image locally for that.
* **Failures (31 pairs, 3%)** are blank walls, doors and glass with
  reflections, where too few distinctive features match:

<img src="outputs/udis/failures.jpg" width="820">

```bash
pip install -r requirements.txt
python get_data.py                       # the 1,106 test pairs, read from a 4.8 GB zip by range requests
python udis_eval.py -o outputs/udis      # about 12 min on one core
```

## N-image panoramas (`stitch.py`, synthetic test)

### Pipeline (`stitch.py`)
1. SIFT (or ORB) keypoints and descriptors.
2. kNN matching + **Lowe ratio test**.
3. **RANSAC homography** per image pair, verified by inlier count.
4. **Automatic ordering** (stretch goal): maximum spanning tree over
   pairwise inlier counts; the most central image is the reference, so
   distortion is spread evenly. Inputs can be given in any order.
5. Homographies chained to the reference, canvas bounds computed, every
   image **inverse-warped** (`warpPerspective`).
6. Blending: **feather** (distance-to-border weights) or **multi-band**
   (Burt-Adelson Laplacian pyramids with seam masks), across 3+ images.

### Run
```bash
python demo.py                                   # shuffled 4-photo synthetic sweep
python stitch.py photos/ -o pano.jpg --blend multiband
python stitch.py a.jpg b.jpg c.jpg --features orb --blend feather
```

### Results (synthetic data)

4 views with small camera rotations and different exposures, given in a
shuffled order: the order is recovered correctly and the panorama has no
visible seams with multi-band blending.

| Input 1 of 4 | Input 2 of 4 |
|---|---|
| <img src="outputs/input_0.jpg" width="420"> | <img src="outputs/input_1.jpg" width="420"> |

| Multi-band panorama | Feather-blended panorama |
|---|---|
| <img src="outputs/panorama_multiband.jpg" width="420"> | <img src="outputs/panorama_feather.jpg" width="420"> |

Console output of `python demo.py`:

```text
feather: 1969x508, detected order [0, 2, 1, 3], true order [0, 2, 1, 3] (or reversed)
multiband: 1969x508, detected order [0, 2, 1, 3], true order [0, 2, 1, 3] (or reversed)
```

Files in [`outputs/`](outputs/): [`demo_log.txt`](outputs/demo_log.txt). Re-running `python demo.py` regenerates all of them.

### Your data
Shoot 4-8 photos of a landmark or the MSA campus, rotating the phone about
its own position (not walking sideways) with about 40 % overlap; lock
exposure if the phone allows. Compare feather vs multi-band and ORB vs SIFT
(time and inlier counts) in the write-up. For very wide (> 120°) sweeps a
cylindrical warp is the natural next step.
