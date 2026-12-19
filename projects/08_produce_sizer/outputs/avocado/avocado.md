9899 photos of 331 avocados (83 test fruits, never seen in training); 154 fruits (all at 10 C) reached 'overripe' during the trial.

| method | stage right | stage within 1 | days-left error (mean) | within 1 day | within 2 days |
|---|---|---|---|---|---|
| colour | 71.5% | 97.9% | 2.44 d | 20% | 44% |
| CNN features | 72.5% | 97.3% | 2.73 d | 22% | 41% |
| colour + CNN features | 74.8% | 98.4% | 2.36 d | 22% | 44% |
| stage lookup (CNN stage, median days) | 74.8% | 98.4% | 2.75 d | 31% | 51% |
| reference: TRUE stage, median days | 100.0% | 100.0% | 2.19 d | 41% | 63% |
| reference: days since the trial began (no photo) | - | - | 2.10 d | 25% | 46% |
| constant (median days left) | 25.5% | 58.8% | 5.53 d | 14% | 23% |

Stage right by storage group (best model): 10 C 75.9%, 20 C 66.3%

Days-left error by the fruit's TRUE stage (10 C test fruits, best model):

| stage | photos | true days left (10th-90th pct) | mean error | within 2 days |
|---|---|---|---|---|
| 1 underripe | 536 | 13-22 | 2.07 d | 49% |
| 2 breaking | 226 | 9-16 | 2.38 d | 40% |
| 3 ripe 1 | 456 | 5-13 | 2.47 d | 45% |
| 4 ripe 2 (last good) | 386 | 1-7 | 2.56 d | 39% |
| 5 overripe | 77 | 0-0 | 2.74 d | 39% |

Days-left error by how far away the end really is (best model): 0-2 days: 2.68, 3-5 days: 2.22, 6-10 days: 2.40, 11-20 days: 2.22, 21-40 days: 2.85
