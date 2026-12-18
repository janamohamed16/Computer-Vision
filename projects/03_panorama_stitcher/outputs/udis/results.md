UDIS-D test set, 1106 real pairs. PSNR (dB) / SSIM in the overlap after warping image 1 onto image 0.

| method | easy | moderate | hard | all | no homography found | s / pair |
|---|---|---|---|---|---|---|
| identity | 15.62 / 0.432 | 12.54 / 0.281 | 10.44 / 0.310 | 12.86 / 0.341 | 0 | 0.00 |
| orb | 23.92 / 0.749 | 21.43 / 0.663 | 20.07 / 0.680 | 21.81 / 0.698 | 28 | 0.06 |
| sift | 24.33 / 0.776 | 22.02 / 0.712 | 20.76 / 0.715 | 22.37 / 0.734 | 31 | 0.20 |
| sift-magsac | 24.41 / 0.777 | 22.13 / 0.713 | 20.73 / 0.714 | 22.43 / 0.734 | 34 | 0.20 |
| sift+ecc | 24.82 / 0.777 | 22.49 / 0.703 | 21.80 / 0.722 | 23.04 / 0.734 | 31 | 0.23 |

ECC refinement improved 625 of 1106 pairs by more than 0.05 dB.
