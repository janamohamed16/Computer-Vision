Results on 33 real DNG photos (mean / median).

| demosaicing (PSNR vs binned ground truth) | mean | median |
|---|---|---|
| bilinear | 32.21 dB | 32.47 dB |
| ea | 32.09 dB | 32.43 dB |
| vng | 28.95 dB | 29.45 dB |

| white balance (angular error vs phone AWB) | mean | median |
|---|---|---|
| gray world | 3.06° | 2.35° |
| white patch | 4.08° | 2.70° |
| shades of gray | 4.82° | 3.20° |

| whole pipeline vs LibRaw | mean | median |
|---|---|---|
| PSNR | 39.01 dB | 39.18 dB |
| colour difference (Delta E 76) | 2.55 | 2.61 |

| colour difference vs the phone's own JPEG (Delta E 76) | mean | median |
|---|---|---|
| ours (fixed exposure) | 22.15 | 21.77 |
| ours + auto exposure + S-curve | 17.08 | 14.12 |
| LibRaw | 22.21 | 21.96 |
