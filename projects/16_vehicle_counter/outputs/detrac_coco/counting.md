| video | weather | true vehicles | counted | count error | crossing precision | crossing recall | class accuracy (matched) | coco box precision / recall |
|---|---|---|---|---|---|---|---|---|
| MVI_39051 | sunny | 28 | 26 | -7% | 100% | 93% | 62% | 85% / 80% |
| MVI_39271 | sunny | 45 | 49 | +9% | 90% | 98% | 80% | 76% / 91% |
| MVI_40701 | cloudy | 59 | 55 | -7% | 91% | 85% | 76% | 88% / 78% |
| MVI_40854 | cloudy | 72 | 69 | -4% | 96% | 92% | 82% | 93% / 87% |
| MVI_40864 | rainy | 55 | 72 | +31% | 67% | 87% | 69% | 90% / 63% |
| MVI_40892 | rainy | 69 | 90 | +30% | 59% | 77% | 72% | 86% / 57% |
| MVI_40743 | night | 67 | 66 | -1% | 92% | 91% | 59% | 78% / 87% |
| MVI_40793 | night | 79 | 71 | -10% | 93% | 84% | 67% | 84% / 80% |
| **all** | | 474 | 498 | +5% | 83% | 87% | 71% | |

Per-class tallies over the 8 videos (true / counted):

| class | true | counted |
|---|---|---|
| car | 401 | 318 |
| van | 25 | 79 |
| bus | 46 | 83 |
| others | 2 | 18 |

Class confusion of matched crossings (rows true, columns predicted):

| true \ predicted | car | van | bus | others |
|---|---|---|---|---|
| car | 250 | 49 | 32 | 15 |
| van | 8 | 11 | 4 | 0 |
| bus | 7 | 5 | 31 | 0 |
| others | 0 | 0 | 0 | 2 |
