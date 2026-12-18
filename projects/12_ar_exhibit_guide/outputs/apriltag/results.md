**circle** (89 frames, 13702 tag views)

| detector | detected | corner err. mean / median / p95 (px) | position err. median | rotation err. median / p95 | s / frame |
|---|---|---|---|---|---|
| apriltag3 | 84.8% | 0.162 / 0.152 / 0.252 | 2.8 mm (0.09 %) | 0.40 / 1.55 deg | 0.16 |
| opencv-apriltag | 71.5% | 0.317 / 0.311 / 0.503 | 6.8 mm (0.24 %) | 0.69 / 6.79 deg | 0.28 |
| opencv-contour | 80.6% | 0.734 / 0.720 / 1.031 | 54.6 mm (1.83 %) | 0.84 / 5.48 deg | 0.03 |
| opencv-none | 80.6% | 0.617 / 0.608 / 0.847 | 35.0 mm (1.20 %) | 1.13 / 18.91 deg | 0.03 |
| opencv-subpix | 80.6% | 0.317 / 0.256 / 0.625 | 17.6 mm (0.59 %) | 0.45 / 1.77 deg | 0.03 |

Same circle tags for every detector (only tag views all detectors found):

| detector | corner err. median (px) | position err. median | rotation err. median / p95 |
|---|---|---|---|
| apriltag3 | 0.150 | 2.7 mm (0.09 %) | 0.40 / 1.72 deg |
| opencv-apriltag | 0.311 | 6.8 mm (0.24 %) | 0.70 / 7.02 deg |
| opencv-contour | 0.720 | 51.5 mm (1.75 %) | 0.84 / 6.33 deg |
| opencv-none | 0.609 | 32.9 mm (1.15 %) | 1.18 / 22.66 deg |
| opencv-subpix | 0.245 | 16.4 mm (0.56 %) | 0.42 / 1.73 deg |

**forward** (50 frames, 7700 tag views)

| detector | detected | corner err. mean / median / p95 (px) | position err. median | rotation err. median / p95 | s / frame |
|---|---|---|---|---|---|
| apriltag3 | 62.3% | 0.200 / 0.192 / 0.304 | 34.2 mm (0.55 %) | 4.12 / 25.64 deg | 0.14 |
| opencv-apriltag | 29.9% | 0.375 / 0.387 / 0.511 | 36.3 mm (0.86 %) | 0.67 / 19.10 deg | 0.26 |
| opencv-contour | 33.2% | 0.672 / 0.668 / 1.022 | 110.1 mm (2.37 %) | 1.59 / 26.96 deg | 0.02 |
| opencv-none | 33.2% | 0.586 / 0.599 / 0.848 | 67.1 mm (1.52 %) | 2.56 / 31.20 deg | 0.02 |
| opencv-subpix | 33.2% | 0.357 / 0.344 / 0.579 | 51.3 mm (1.01 %) | 2.12 / 30.43 deg | 0.02 |

Same forward tags for every detector (only tag views all detectors found):

| detector | corner err. median (px) | position err. median | rotation err. median / p95 |
|---|---|---|---|
| apriltag3 | 0.185 | 7.8 mm (0.20 %) | 0.80 / 26.47 deg |
| opencv-apriltag | 0.389 | 32.0 mm (0.83 %) | 0.51 / 14.79 deg |
| opencv-contour | 0.693 | 80.9 mm (2.18 %) | 0.91 / 23.71 deg |
| opencv-none | 0.610 | 48.1 mm (1.33 %) | 2.06 / 30.97 deg |
| opencv-subpix | 0.283 | 28.0 mm (0.77 %) | 1.07 / 29.71 deg |
