| video | weather | true vehicles | counted | count error | crossing precision | crossing recall | class accuracy (matched) | MOG2 box precision / recall |
|---|---|---|---|---|---|---|---|---|
| MVI_39051 | sunny | 28 | 31 | +11% | 81% | 89% | 72% | 40% / 52% |
| MVI_39271 | sunny | 45 | 34 | -24% | 94% | 71% | 84% | 53% / 40% |
| MVI_40701 | cloudy | 59 | 53 | -10% | 77% | 69% | 54% | 32% / 27% |
| MVI_40854 | cloudy | 72 | 67 | -7% | 82% | 76% | 80% | 58% / 36% |
| MVI_40864 | rainy | 55 | 66 | +20% | 65% | 78% | 67% | 31% / 10% |
| MVI_40892 | rainy | 69 | 49 | -29% | 76% | 54% | 62% | 40% / 19% |
| MVI_40743 | night | 67 | 73 | +9% | 79% | 87% | 71% | 42% / 42% |
| MVI_40793 | night | 79 | 84 | +6% | 69% | 73% | 67% | 25% / 20% |
| **all** | | 474 | 457 | -4% | 76% | 74% | 70% | |

Per-class tallies over the 8 videos (true / counted):

| class | true | counted |
|---|---|---|
| car | 401 | 298 |
| van | 25 | 39 |
| bus | 46 | 94 |
| others | 2 | 26 |

Class confusion of matched crossings (rows true, columns predicted):

| true \ predicted | car | van | bus | others |
|---|---|---|---|---|
| car | 210 | 20 | 47 | 12 |
| van | 7 | 10 | 4 | 1 |
| bus | 13 | 0 | 22 | 1 |
| others | 1 | 0 | 0 | 1 |
