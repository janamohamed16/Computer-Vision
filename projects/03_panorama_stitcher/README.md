# 03 · Landmark & Campus Panorama Stitcher

From-scratch N-image stitching (it does **not** call `cv2.Stitcher`).

## Pipeline (`stitch.py`)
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

## Run
```bash
python demo.py                                   # shuffled 4-photo synthetic sweep
python stitch.py photos/ -o pano.jpg --blend multiband
python stitch.py a.jpg b.jpg c.jpg --features orb --blend feather
```

## Results (synthetic data)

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

## Your data
Shoot 4-8 photos of a landmark or the MSA campus, rotating the phone about
its own position (not walking sideways) with about 40 % overlap; lock
exposure if the phone allows. Compare feather vs multi-band and ORB vs SIFT
(time and inlier counts) in the write-up. For very wide (> 120°) sweeps a
cylindrical warp is the natural next step.
