**Same car park, later days** (accuracy per bay-photo on the test days)

| method | pucpr | ufpr04 | ufpr05 | state changes predicted / true |
|---|---|---|---|---|
| edge | 89.42% | 75.85% | 81.33% | 10645 / 4031 |
| features | 99.75% | 82.65% | 96.88% | 8118 / 4031 |
| cnn | 99.90% | 89.64% | 97.38% | 6488 / 4031 |
| cnn + smoothing | 99.83% | 90.22% | 96.96% | 4114 / 4031 |

**Accuracy by weather** (cnn + smoothing)

| lot | cloudy | rainy | sunny |
|---|---|---|---|
| pucpr | 99.85% | 99.73% | 99.86% |
| ufpr04 | 92.62% | 92.75% | 85.76% |
| ufpr05 | 99.54% | 98.48% | 96.33% |

**New car park** (trained on the other two, tested on this one)

| method | pucpr | ufpr04 | ufpr05 |
|---|---|---|---|
| edge | 90.24% | 75.32% | 83.62% |
| features | 88.33% | 78.22% | 91.02% |
| cnn | 96.70% | 80.82% | 89.44% |
| cnn + smoothing | 96.93% | 80.75% | 89.42% |
