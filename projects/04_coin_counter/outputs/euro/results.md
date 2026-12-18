Test: 26 photos, 220 coins from groups gp1, gp7 (never seen in training).

| method | precision | recall | count error / photo | count exact | denomination correct | value error (EUR) / photo | total exact |
|---|---|---|---|---|---|---|---|
| Hough circles | 86.3% | 100.0% | 1.35 | 27% | - | - | - |
| Faster R-CNN | 96.1% | 90.0% | 0.92 | 42% | 63.1% | 0.71 | 0% |
| Faster R-CNN + size-aware relabel | 96.1% | 90.0% | 0.92 | 42% | 61.1% | 1.02 | 0% |

Denomination from the labelled boxes (no detection errors): appearance only 53.2%, appearance + relative size 61.8%; metal family (copper / gold / bimetal) right 93.6%, denomination right when the family is right 66.0%.
